import torch
import torch.nn as nn
import copy
import os
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, confusion_matrix, precision_recall_curve, \
    precision_score
from models import binary_cross_entropy, cross_entropy_logits, entropy_logits, RandomLayer, pairwise_ranking_loss
from prettytable import PrettyTable
from domain_adaptator import ReverseLayerF, calc_gradient_penalty
from tqdm import tqdm
import torch.nn.functional as F
from rdkit import Chem


class Trainer(object):
    def __init__(self, model, optim, device, train_dataloader, val_dataloader, test_dataloader, opt_da=None,
                 discriminator=None,
                 experiment=None, alpha=1, **config):
        self.model = model
        self.optim = optim
        self.device = device
        self.epochs = config["SOLVER"]["MAX_EPOCH"]
        self.current_epoch = 0
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.test_dataloader = test_dataloader
        self.is_da = config["DA"]["USE"]
        self.alpha = alpha
        self.n_class = config["DECODER"]["BINARY"]
        if opt_da:
            self.optim_da = opt_da
        if self.is_da:
            self.da_method = config["DA"]["METHOD"]
            self.domain_dmm = discriminator
            if config["DA"]["RANDOM_LAYER"] and not config["DA"]["ORIGINAL_RANDOM"]:
                self.random_layer = nn.Linear(in_features=config["DECODER"]["IN_DIM"] * self.n_class,
                                              out_features=config["DA"]
                                              ["RANDOM_DIM"], bias=False).to(self.device)
                torch.nn.init.normal_(self.random_layer.weight, mean=0, std=1)
                for param in self.random_layer.parameters():
                    param.requires_grad = False
            elif config["DA"]["RANDOM_LAYER"] and config["DA"]["ORIGINAL_RANDOM"]:
                self.random_layer = RandomLayer([config["DECODER"]["IN_DIM"], self.n_class], config["DA"]["RANDOM_DIM"])
                if torch.cuda.is_available():
                    self.random_layer.cuda()
            else:
                self.random_layer = False
        self.da_init_epoch = config["DA"]["INIT_EPOCH"]
        self.init_lamb_da = config["DA"]["LAMB_DA"]
        self.da_beta = config["DA"]["BETA"]
        self.mmd_sigma = config["DA"].get("MMD_SIGMA", 1.0)
        self.batch_size = config["SOLVER"]["BATCH_SIZE"]
        self.use_da_entropy = config["DA"]["USE_ENTROPY"]
        self.nb_training = len(self.train_dataloader)
        self.step = 0
        self.experiment = experiment

        self.best_model = None
        self.best_epoch = None
        self.best_auroc = 0
        self.best_auprc = 0

        self.train_loss_epoch = []
        self.train_model_loss_epoch = []
        self.train_da_loss_epoch = []
        self.train_bce_loss_epoch = []
        self.train_tgt_bce_loss_epoch = []
        self.train_pairwise_loss_epoch = []
        self.val_loss_epoch, self.val_auroc_epoch = [], []
        self.test_metrics = {}
        self.config = config
        self.output_dir = config["RESULT"]["OUTPUT_DIR"]

        # Early stopping variables
        self.best_model_loss = float('inf')
        self.early_stopping_counter = 0
        self.early_stopping_enabled = self.config["SOLVER"].get("EARLY_STOPPING_ENABLED", False)
        self.early_stopping_patience = self.config["SOLVER"].get("EARLY_STOPPING_PATIENCE", 5)
        self.early_stopping_min_delta = self.config["SOLVER"].get("EARLY_STOPPING_MIN_DELTA", 0.01)
        self.label_smoothing = self.config["SOLVER"].get("LABEL_SMOOTHING", 0.0)
        self.focal_gamma = self.config["SOLVER"].get("FOCAL_GAMMA", 0.0)

        self.pairwise_weight = self.config["SOLVER"].get("PAIRWISE_RANKING_WEIGHT", 0.0)
        self.pairwise_margin = self.config["SOLVER"].get("PAIRWISE_RANKING_MARGIN", 1.0)

        valid_metric_header = ["# Epoch", "AUROC", "AUPRC", "Val_loss"]
        test_metric_header = ["# Best Epoch", "AUROC", "AUPRC", "F1", "Sensitivity", "Specificity", "Accuracy",
                              "Threshold", "Test_loss"]
        if not self.is_da:
            train_metric_header = ["# Epoch", "Train_loss"]
        else:
            train_metric_header = ["# Epoch", "Train_loss", "Model_loss", "epoch_lamb_da", "da_loss", "BCE_loss", "Tgt_BCE", "Pairwise_loss"]
        self.val_table = PrettyTable(valid_metric_header)
        self.test_table = PrettyTable(test_metric_header)
        self.train_table = PrettyTable(train_metric_header)

        self.original_random = config["DA"]["ORIGINAL_RANDOM"]

    def _prepare_esm(self, esm):
        return torch.as_tensor(esm, dtype=torch.float32, device=self.device).reshape(
            esm.shape[0], 1, 1280
        )

    @staticmethod
    def _metric_values(*values):
        # One device-to-host transfer instead of an .item() synchronization per loss.
        return torch.stack([value.detach().reshape(()) for value in values]).cpu().tolist()

    def da_lambda_decay(self):
        delta_epoch = self.current_epoch - self.da_init_epoch
        non_init_epoch = self.epochs - self.da_init_epoch
        p = (self.current_epoch + delta_epoch * self.nb_training) / (
                non_init_epoch * self.nb_training
        )
        grow_fact = 2.0 / (1.0 + np.exp(-10 * p)) - 1
        return self.init_lamb_da * grow_fact

    def train(self):
        float2str = lambda x: '%0.4f' % x
        interrupted = False
        try:
            for i in range(self.epochs):
                self.current_epoch += 1
                if not self.is_da:
                    train_loss = self.train_epoch()
                    train_lst = ["epoch " + str(self.current_epoch)] + list(map(float2str, [train_loss]))
                    if self.experiment:
                        self.experiment.log_metric("train_epoch model loss", train_loss, epoch=self.current_epoch)
                    current_model_loss = train_loss  # Use train_loss when domain adaptation is disabled.
                else:
                    train_loss, model_loss, da_loss, epoch_lamb, bce_loss, tgt_bce, pairwise_loss = self.train_da_epoch()
                    train_lst = ["epoch " + str(self.current_epoch)] + list(map(float2str, [train_loss, model_loss,
                                                                                            epoch_lamb, da_loss, bce_loss, tgt_bce, pairwise_loss]))
                    self.train_model_loss_epoch.append(model_loss)
                    self.train_da_loss_epoch.append(da_loss)
                    self.train_bce_loss_epoch.append(bce_loss)
                    self.train_tgt_bce_loss_epoch.append(tgt_bce)
                    if self.experiment:
                        self.experiment.log_metric("train_epoch total loss", train_loss, epoch=self.current_epoch)
                        self.experiment.log_metric("train_epoch model loss", model_loss, epoch=self.current_epoch)
                        self.experiment.log_metric("train_epoch bce loss", bce_loss, epoch=self.current_epoch)
                        if self.current_epoch >= self.da_init_epoch:
                            self.experiment.log_metric("train_epoch da loss", da_loss, epoch=self.current_epoch)
                    current_model_loss = model_loss
                self.train_table.add_row(train_lst)
                self.train_loss_epoch.append(train_loss)
                auroc, auprc, val_loss = self.test(dataloader="val")
                if self.experiment:
                    self.experiment.log_metric("valid_epoch model loss", val_loss, epoch=self.current_epoch)
                    self.experiment.log_metric("valid_epoch auroc", auroc, epoch=self.current_epoch)
                    self.experiment.log_metric("valid_epoch auprc", auprc, epoch=self.current_epoch)
                val_lst = ["epoch " + str(self.current_epoch)] + list(map(float2str, [auroc, auprc, val_loss]))
                self.val_table.add_row(val_lst)
                self.val_loss_epoch.append(val_loss)
                self.val_auroc_epoch.append(auroc)
                if auprc >= self.best_auprc:
                    self.best_model = copy.deepcopy(self.model)
                    self.best_auroc = auroc
                    self.best_auprc = auprc
                    self.best_epoch = self.current_epoch
                print('Validation at Epoch ' + str(self.current_epoch) + ' with validation loss ' + str(val_loss), " AUROC "
                      + str(auroc) + " AUPRC " + str(auprc))

                # Early stopping logic based on training model_loss
                if self.early_stopping_enabled:
                    if self.best_model_loss - current_model_loss < self.early_stopping_min_delta:
                        # The improvement is smaller than the threshold.
                        self.early_stopping_counter += 1
                        print(f'Early stopping counter: {self.early_stopping_counter}/{self.early_stopping_patience} (best_loss: {self.best_model_loss:.4f}, current_loss: {current_model_loss:.4f}, delta: {self.best_model_loss - current_model_loss:.4f})')

                        if self.early_stopping_counter >= self.early_stopping_patience:
                            print(f'Early stopping triggered at epoch {self.current_epoch}')
                            print(f'Best model at epoch {self.best_epoch} with AUPRC {self.best_auprc:.4f}')
                            break
                    else:

                        improvement = self.best_model_loss - current_model_loss
                        self.best_model_loss = current_model_loss
                        self.early_stopping_counter = 0
                        print(f'Model loss improved from {self.best_model_loss + improvement:.4f} to {current_model_loss:.4f} (delta: {improvement:.4f})')
        except KeyboardInterrupt:
            interrupted = True
            print(f"\n{'=' * 60}")
            print(f"训练被中断于第 {self.current_epoch} 轮")
            print(f"最佳模型来自第 {self.best_epoch} 轮 (AUPRC={self.best_auprc:.4f})")
            print(f"将使用当前最佳模型进行测试并保存结果...")
            print(f"{'=' * 60}\n")

        if self.best_model is None:
            self.best_model = copy.deepcopy(self.model)
            self.best_epoch = self.current_epoch

        auroc, auprc, f1, sensitivity, specificity, accuracy, test_loss, thred_optim, precision, cm1, y_pred, thred_optim, y_pred = self.test(
            dataloader="test")
        test_lst = ["epoch " + str(self.best_epoch)] + list(map(float2str, [auroc, auprc, f1, sensitivity, specificity,
                                                                            accuracy, thred_optim, test_loss]))
        self.test_table.add_row(test_lst)
        print('Test at Best Model of Epoch ' + str(self.best_epoch) + ' with test loss ' + str(test_loss), " AUROC "
              + str(auroc) + " AUPRC " + str(auprc) + " f1-score " + str(f1) + " Specificity " +
              str(specificity) + " Accuracy " + str(accuracy) + " Thred_optim " + str(thred_optim))
        self.test_metrics["auroc"] = auroc
        self.test_metrics["auprc"] = auprc
        self.test_metrics["test_loss"] = test_loss
        self.test_metrics["sensitivity"] = sensitivity
        self.test_metrics["specificity"] = specificity
        self.test_metrics["accuracy"] = accuracy
        self.test_metrics["thred_optim"] = thred_optim
        self.test_metrics["best_epoch"] = self.best_epoch
        self.test_metrics["F1"] = f1
        self.test_metrics["Precision"] = precision
        self.save_result()
        if self.experiment:
            self.experiment.log_metric("valid_best_auroc", self.best_auroc)
            self.experiment.log_metric("valid_best_auprc", self.best_auprc)
            self.experiment.log_metric("valid_best_epoch", self.best_epoch)
            self.experiment.log_metric("test_auroc", self.test_metrics["auroc"])
            self.experiment.log_metric("test_auprc", self.test_metrics["auprc"])
            self.experiment.log_metric("test_sensitivity", self.test_metrics["sensitivity"])
            self.experiment.log_metric("test_specificity", self.test_metrics["specificity"])
            self.experiment.log_metric("test_accuracy", self.test_metrics["accuracy"])
            self.experiment.log_metric("test_threshold", self.test_metrics["thred_optim"])
            self.experiment.log_metric("test_f1", self.test_metrics["F1"])
            self.experiment.log_metric("test_precision", self.test_metrics["Precision"])
        return self.test_metrics

    def save_result(self):
        import os

        # Ensure the output directory exists
        os.makedirs(self.output_dir, exist_ok=True)

        # Define the file path
        test_prettytable_file = os.path.join(self.output_dir,
                                             "test_hyper_markdowntable_of_prediction_with_trained_model.txt")

        # Open the file in write mode; this will create the file if it doesn't exist
        with open(test_prettytable_file, 'w') as fp:
            fp.write(self.test_table.get_string())
        if self.config["RESULT"]["SAVE_MODEL"]:
            torch.save(self.best_model.state_dict(),
                       os.path.join(self.output_dir, f"best_model_hyper_epoch_{self.best_epoch}.pth"))
            torch.save(self.model.state_dict(),
                       os.path.join(self.output_dir, f"model_hyper_epoch_{self.current_epoch}.pth"))
        state = {
            "train_epoch_loss": self.train_loss_epoch,
            "val_epoch_loss": self.val_loss_epoch,
            "test_metrics": self.test_metrics,
            "config": self.config
        }
        if self.is_da:
            state["train_model_loss"] = self.train_model_loss_epoch
            state["train_da_loss"] = self.train_da_loss_epoch
            state["train_bce_loss"] = self.train_bce_loss_epoch
            state["train_tgt_bce_loss"] = self.train_tgt_bce_loss_epoch
            state["da_init_epoch"] = self.da_init_epoch
        if self.pairwise_weight > 0:
            state["train_pairwise_loss"] = self.train_pairwise_loss_epoch
        torch.save(state, os.path.join(self.output_dir, f"result_hyper_metrics.pt"))

        val_prettytable_file = os.path.join(self.output_dir, "valid_hyper_markdowntable.txt")
        test_prettytable_file = os.path.join(self.output_dir, "test_hyper_markdowntable.txt")
        train_prettytable_file = os.path.join(self.output_dir, "train_hyper_markdowntable.txt")
        with open(val_prettytable_file, 'w') as fp:
            fp.write(self.val_table.get_string())
        with open(test_prettytable_file, 'w') as fp:
            fp.write(self.test_table.get_string())
        with open(train_prettytable_file, "w") as fp:
            fp.write(self.train_table.get_string())

    def _compute_entropy_weights(self, logits):
        entropy = entropy_logits(logits)
        entropy = ReverseLayerF.apply(entropy, self.alpha)
        entropy_w = 1.0 + torch.exp(-entropy)
        return entropy_w

    def train_epoch(self):
        self.model.train()
        train_drug_features, train_protein_features = [], []
        loss_epoch = 0
        num_batches = len(self.train_dataloader)
        for i, (v_d, raw_smiles, preprocessed_smiles, sm, v_p, esm, labels, hyperedges_list, hyperedge_types, bond_feats) in enumerate(tqdm(self.train_dataloader)):

            if i == 0:
                print(f"\n[Epoch {self.current_epoch}] SMILES: {preprocessed_smiles[0]}")
                mol = Chem.MolFromSmiles(preprocessed_smiles[0])
                num_atoms_graph0_real = mol.GetNumAtoms()

                hyperedges_graph0 = []
                types_graph0 = []
                for he, htype in zip(hyperedges_list, hyperedge_types):
                    if all(0 <= v < num_atoms_graph0_real for v in he):
                        hyperedges_graph0.append(he)
                        types_graph0.append(htype)

                cyclic_hyperedges = []
                functional_hyperedges = []
                specific_atom_hyperedges = []
                for he, htype in zip(hyperedges_graph0, types_graph0):
                    if htype == 0:
                        cyclic_hyperedges.append(he)
                    elif htype == 1:
                        functional_hyperedges.append(he)
                    elif htype == 2:
                        specific_atom_hyperedges.append(he)

                print(f"  原子数: {num_atoms_graph0_real}")
                print(f"  环超边: {len(cyclic_hyperedges)}个")
                if cyclic_hyperedges:
                    print(f"    环超边大小: {[len(he) for he in cyclic_hyperedges]}")
                    print(f"    环超边列表: {cyclic_hyperedges}")
                print(f"  官能团超边: {len(functional_hyperedges)}个")
                if functional_hyperedges:
                    print(f"    官能团超边大小: {[len(he) for he in functional_hyperedges]}")
                    print(f"    官能团超边列表: {functional_hyperedges}")
                print(f"  特定原子超边: {len(specific_atom_hyperedges)}个")
                if specific_atom_hyperedges:
                    print(f"    特定原子超边大小: {[len(he) for he in specific_atom_hyperedges]}")
                    print(f"    特定原子超边列表: {specific_atom_hyperedges}")

                all_hyperedges = cyclic_hyperedges + functional_hyperedges + specific_atom_hyperedges
                covered_atoms = set()
                for he in all_hyperedges:
                    covered_atoms.update(he)

                covered_count = len(covered_atoms)
                coverage_ratio = covered_count / num_atoms_graph0_real if num_atoms_graph0_real > 0 else 0.0

                print(f"  超边包含原子数: {covered_count}/{num_atoms_graph0_real} ({coverage_ratio:.1%})")

                if coverage_ratio < 1.0:
                    uncovered_atoms = set(range(num_atoms_graph0_real)) - covered_atoms
                    print(f"  未覆盖原子索引: {sorted(uncovered_atoms)}")

            total_nodes = v_d.num_nodes()
            if self.current_epoch == 1 and i == 0:
                # Collation has flattened all hyperedges and shifted their
                # atom indices into the batched graph's global index space.
                for he in hyperedges_list:
                        # Check the hyperedge length.
                    if len(he) < 2:
                        print("Bad hyperedge (len<2):", he)
                        # Check the node indices.
                    for idx in he:
                        if idx < 0 or idx >= total_nodes:
                            print("ERROR SMILES hyperedge index")
                            print("Illegal atom index:", idx)
                            print("total batch nodes:", total_nodes)
                            print("hyperedge:", he)
                            raise ValueError("Illegal hyperedge node index")


            self.step += 1
            esm = self._prepare_esm(esm)
            v_d, v_p, labels = v_d.to(self.device), v_p.to(self.device), labels.float().to(self.device)
            self.optim.zero_grad()
            device = self.device

            v_d, v_p, f, score = self.model(
                v_d, sm, v_p, esm,
                hyperedges_list, hyperedge_types, device,
            )
            # train_drug_features.append(f)
            # train_protein_features.append(v_p)
            if self.n_class == 1:
                n, bce = binary_cross_entropy(score, labels, label_smoothing=self.label_smoothing)
            else:
                n, bce = cross_entropy_logits(score, labels, label_smoothing=self.label_smoothing, focal_gamma=self.focal_gamma)

            loss = bce

            loss.backward()
            self.optim.step()
            loss_value = self._metric_values(loss)[0]
            loss_epoch += loss_value
            if self.experiment:
                self.experiment.log_metric("train_step model loss", loss_value, step=self.step)
        loss_epoch = loss_epoch / num_batches
        print('Training at Epoch ' + str(self.current_epoch) + ' with training loss ' + str(loss_epoch))

        return loss_epoch

    def train_da_epoch(self):
        self.model.train()
        total_loss_epoch = 0
        model_loss_epoch = 0
        da_loss_epoch = 0
        epoch_lamb_da = 0
        bce_loss_epoch = 0
        tgt_bce_epoch = 0
        pairwise_loss_epoch = 0
        if self.current_epoch >= self.da_init_epoch:
            # epoch_lamb_da = self.da_lambda_decay()
            epoch_lamb_da = 1
            if self.experiment:
                self.experiment.log_metric("DA loss lambda", epoch_lamb_da, epoch=self.current_epoch)
        num_batches = len(self.train_dataloader)
        for i, (batch_s, batch_t) in enumerate(tqdm(self.train_dataloader)):
            self.step += 1
            v_d, raw_smiles_src, preprocessed_smiles_src, sm, v_p, esm, labels, hyperedges_list, hyperedge_types, bond_feats = batch_s[0].to(self.device), batch_s[1], batch_s[2], batch_s[3].to(
                self.device), batch_s[4].float().to(self.device), self._prepare_esm(
                batch_s[5]), batch_s[6].to(self.device), batch_s[7], batch_s[8], batch_s[9].to(self.device)

            if i == 0:
                print(f"\n[Epoch {self.current_epoch}] 源域 SMILES:")
                print(f"  原始SMILES: {raw_smiles_src[0]}")
                print(f"  预处理后SMILES: {preprocessed_smiles_src[0]}")
                mol = Chem.MolFromSmiles(preprocessed_smiles_src[0])
                num_atoms_graph0_real = mol.GetNumAtoms()

                hyperedges_graph0 = []
                types_graph0 = []
                for he, htype in zip(hyperedges_list, hyperedge_types):
                    if all(0 <= v < num_atoms_graph0_real for v in he):
                        hyperedges_graph0.append(he)
                        types_graph0.append(htype)

                cyclic_hyperedges = []
                functional_hyperedges = []
                specific_atom_hyperedges = []
                for he, htype in zip(hyperedges_graph0, types_graph0):
                    if htype == 0:
                        cyclic_hyperedges.append(he)
                    elif htype == 1:
                        functional_hyperedges.append(he)
                    elif htype == 2:
                        specific_atom_hyperedges.append(he)

                print(f"  原子数: {num_atoms_graph0_real}")
                print(f"  环超边: {len(cyclic_hyperedges)}个")
                if cyclic_hyperedges:
                    print(f"    环超边大小: {[len(he) for he in cyclic_hyperedges]}")
                    print(f"    环超边列表: {cyclic_hyperedges}")
                print(f"  官能团超边: {len(functional_hyperedges)}个")
                if functional_hyperedges:
                    print(f"    官能团超边大小: {[len(he) for he in functional_hyperedges]}")
                    print(f"    官能团超边列表: {functional_hyperedges}")
                print(f"  特定原子超边: {len(specific_atom_hyperedges)}个")
                if specific_atom_hyperedges:
                    print(f"    特定原子超边大小: {[len(he) for he in specific_atom_hyperedges]}")
                    print(f"    特定原子超边列表: {specific_atom_hyperedges}")

                all_hyperedges = cyclic_hyperedges + functional_hyperedges + specific_atom_hyperedges
                covered_atoms = set()
                for he in all_hyperedges:
                    covered_atoms.update(he)

                covered_count = len(covered_atoms)
                coverage_ratio = covered_count / num_atoms_graph0_real if num_atoms_graph0_real > 0 else 0.0

                print(f"  超边包含原子数: {covered_count}/{num_atoms_graph0_real} ({coverage_ratio:.1%})")

                if coverage_ratio < 1.0:
                    uncovered_atoms = set(range(num_atoms_graph0_real)) - covered_atoms
                    print(f"  未覆盖原子索引: {sorted(uncovered_atoms)}")

            # Per-batch coverage diagnostics are omitted in normal training.

            v_d_t, raw_smiles_tgt, preprocessed_smiles_tgt, smt, v_p_t, esmt, labelst, hyperedges_list_t, hyperedge_types_t, bond_feats_t = batch_t[0].to(self.device), batch_t[1], batch_t[2], batch_t[3].to(
                self.device), batch_t[4].to(self.device), self._prepare_esm(batch_t[5]), batch_t[6].float().to(self.device), batch_t[7], batch_t[8], batch_t[9].to(self.device)

            self.optim.zero_grad()
            self.optim_da.zero_grad()

            device = self.device
            v_p_prot = v_p.clone()
            try:
                v_d, v_p, f, score = self.model(
                    v_d, sm, v_p, esm,
                    hyperedges_list, hyperedge_types, device,
                )
            except Exception as e:
                print(f"\n========== ERROR BATCH (Source Domain) ==========")
                print(f"Batch index: {i}")
                print(f"Source SMILES: {preprocessed_smiles_src}")
                print(f"Hyperedges count: {len(hyperedges_list)}")
                print(f"Error type: {type(e).__name__}")
                print(f"Error message: {str(e)}")
                import traceback
                traceback.print_exc()
                raise e

            if self.n_class == 1:
                n, bce = binary_cross_entropy(score, labels, label_smoothing=self.label_smoothing)
            else:
                n, bce = cross_entropy_logits(score, labels, label_smoothing=self.label_smoothing, focal_gamma=self.focal_gamma)
            # model_loss can modify bce in-place when optional losses are enabled.
            bce_metric = bce.detach().clone()

            zero = score.new_zeros(())
            pairwise_loss = tgt_bce = da_loss = zero

            model_loss = bce

            if self.pairwise_weight > 0:
                pairwise_loss = pairwise_ranking_loss(score, labels, v_p_prot, margin=self.pairwise_margin)
                model_loss += self.pairwise_weight * pairwise_loss

            if self.current_epoch >= self.da_init_epoch:
                try:
                    v_d_t, v_p_t, f_t, t_score = self.model(
                        v_d_t, smt, v_p_t, esmt,
                        hyperedges_list_t, hyperedge_types_t, device,
                    )
                except Exception as e:
                    print(f"\n========== ERROR BATCH (Target Domain) ==========")
                    print(f"Batch index: {i}")
                    print(f"Target SMILES: {preprocessed_smiles_tgt}")
                    print(f"Hyperedges count: {len(hyperedges_list_t)}")
                    print(f"Error type: {type(e).__name__}")
                    print(f"Error message: {str(e)}")
                    import traceback
                    traceback.print_exc()
                    raise e

                with torch.no_grad():
                    if self.n_class == 1:
                        _, tgt_bce = binary_cross_entropy(t_score, labelst, label_smoothing=0.0)
                    else:
                        _, tgt_bce = cross_entropy_logits(t_score, labelst, label_smoothing=0.0)
                if self.da_method == "CDAN":
                    reverse_f = ReverseLayerF.apply(f, self.alpha)
                    softmax_output = torch.nn.Softmax(dim=1)(score)
                    softmax_output = softmax_output.detach()
                    if self.original_random:
                        random_out = self.random_layer.forward([reverse_f, softmax_output])
                        adv_output_src_score = self.domain_dmm(random_out.view(-1, random_out.size(1)))
                        # GRL is identity in forward; detach the same projection for GP.
                        feature_no_grl = random_out.detach()
                    else:
                        feature = torch.bmm(softmax_output.unsqueeze(2), reverse_f.unsqueeze(1))
                        feature = feature.view(-1, softmax_output.size(1) * reverse_f.size(1))
                        # Compute features for the gradient penalty without a gradient reversal layer.
                        feature_no_grl = torch.bmm(softmax_output.unsqueeze(2), f.detach().unsqueeze(1))
                        feature_no_grl = feature_no_grl.view(-1, softmax_output.size(1) * f.size(1))
                        if self.random_layer:
                            random_out = self.random_layer.forward(feature)
                            adv_output_src_score = self.domain_dmm(random_out)
                        else:
                            adv_output_src_score = self.domain_dmm(feature)

                    reverse_f_t = ReverseLayerF.apply(f_t, self.alpha)
                    softmax_output_t = torch.nn.Softmax(dim=1)(t_score)
                    softmax_output_t = softmax_output_t.detach()
                    if self.original_random:
                        random_out_t = self.random_layer.forward([reverse_f_t, softmax_output_t])
                        adv_output_tgt_score = self.domain_dmm(random_out_t.view(-1, random_out_t.size(1)))
                        feature_no_grl_t = random_out_t.detach()
                    else:
                        feature_t = torch.bmm(softmax_output_t.unsqueeze(2), reverse_f_t.unsqueeze(1))
                        feature_t = feature_t.view(-1, softmax_output_t.size(1) * reverse_f_t.size(1))
                        feature_no_grl_t = torch.bmm(softmax_output_t.unsqueeze(2), f_t.detach().unsqueeze(1))
                        feature_no_grl_t = feature_no_grl_t.view(-1, softmax_output_t.size(1) * f_t.size(1))
                        if self.random_layer:
                            random_out_t = self.random_layer.forward(feature_t)
                            adv_output_tgt_score = self.domain_dmm(random_out_t)
                        else:
                            adv_output_tgt_score = self.domain_dmm(feature_t)

                    if self.use_da_entropy:
                        entropy_src = self._compute_entropy_weights(score)
                        entropy_tgt = self._compute_entropy_weights(t_score)
                        src_weight = entropy_src / torch.sum(entropy_src)
                        tgt_weight = entropy_tgt / torch.sum(entropy_tgt)
                    else:
                        src_weight = None
                        tgt_weight = None

                    n_src, loss_cdan_src = cross_entropy_logits(adv_output_src_score,
                                                                torch.zeros(self.batch_size).to(self.device),
                                                                src_weight)
                    n_tgt, loss_cdan_tgt = cross_entropy_logits(adv_output_tgt_score,
                                                                torch.ones(self.batch_size).to(self.device),
                                                                tgt_weight)

                    gp = calc_gradient_penalty(self.domain_dmm, feature_no_grl, feature_no_grl_t, self.device)
                    da_loss = loss_cdan_src + loss_cdan_tgt + 1.0 * gp
                elif self.da_method == "MMD":

                    f_src = F.normalize(f, p=2, dim=1)
                    f_tgt = F.normalize(f_t, p=2, dim=1)

                    X_norm = (f_src ** 2).sum(1, keepdim=True)   # (bs_src, 1)
                    Y_norm = (f_tgt ** 2).sum(1, keepdim=True)   # (bs_tgt, 1)
                    XX = torch.mm(f_src, f_src.t())              # (bs_src, bs_src)
                    YY = torch.mm(f_tgt, f_tgt.t())              # (bs_tgt, bs_tgt)
                    XY = torch.mm(f_src, f_tgt.t())              # (bs_src, bs_tgt)

                    n_s = f_src.shape[0]
                    n_t = f_tgt.shape[0]

                    with torch.no_grad():
                        sq_dists_src = X_norm + X_norm.t() - 2.0 * XX  # (n_s, n_s)
                        mask = ~torch.eye(n_s, device=self.device, dtype=torch.bool)
                        median_sq_dist = torch.median(sq_dists_src[mask])
                        median_sigma = torch.sqrt(median_sq_dist + 1e-8)

                    mmd_total = 0.0

                    for scale in [0.5, 1.0, 2.0]:
                        sigma_k = median_sigma * scale
                        gamma = 1.0 / (2.0 * sigma_k ** 2)

                        Kxx = torch.exp(-gamma * (X_norm + X_norm.t() - 2.0 * XX))
                        Kyy = torch.exp(-gamma * (Y_norm + Y_norm.t() - 2.0 * YY))
                        Kxy = torch.exp(-gamma * (X_norm + Y_norm.t() - 2.0 * XY))

                        mmd_k = (Kxx.sum() - Kxx.trace()) / max(n_s * (n_s - 1), 1)
                        mmd_k += (Kyy.sum() - Kyy.trace()) / max(n_t * (n_t - 1), 1)
                        mmd_k -= 2.0 * Kxy.mean()
                        mmd_total += mmd_k
                    da_loss = mmd_total / 3.0
                else:
                    raise ValueError(f"The da method {self.da_method} is not supported")
                loss = model_loss + self.da_beta * da_loss
            else:
                loss = model_loss
            
            try:
                loss.backward()
            except Exception as e:
                print(f"\n" + "=" * 80)
                print(f"❌ 反向传播失败 - CUDA 错误")
                print(f"=" * 80)
                print(f"Epoch: {self.current_epoch}")
                print(f"Batch index: {i}")
                
                # Read the node count for each graph from the original batch.
                node_counts = batch_s[0].batch_num_nodes().tolist()
                
                print(f"\n【源域所有分子信息】")
                for idx, sm in enumerate(preprocessed_smiles_src):
                    mol = Chem.MolFromSmiles(sm)
                    num_atoms = mol.GetNumAtoms() if mol else 0

                    start_idx = sum(node_counts[:idx])
                    end_idx = start_idx + node_counts[idx]

                    mol_hyperedges = []
                    mol_hyperedge_types = []
                    for he, htype in zip(hyperedges_list, hyperedge_types):
                        if all(start_idx <= v < end_idx for v in he):
                            local_he = [v - start_idx for v in he]
                            mol_hyperedges.append(local_he)
                            mol_hyperedge_types.append(htype)

                    cyclic = [he for he, ht in zip(mol_hyperedges, mol_hyperedge_types) if ht == 0]
                    functional = [he for he, ht in zip(mol_hyperedges, mol_hyperedge_types) if ht == 1]
                    specific = [he for he, ht in zip(mol_hyperedges, mol_hyperedge_types) if ht == 2]
                    
                    print(f"  [{idx:2d}] SMILES: {sm}")
                    print(f"      原子数: {num_atoms}")
                    print(f"      环超边: {len(cyclic)}个")
                    if cyclic:
                        print(f"        环超边大小: {[len(he) for he in cyclic]}")
                        print(f"        环超边列表: {cyclic}")
                    print(f"      官能团超边: {len(functional)}个")
                    print(f"      特定原子超边: {len(specific)}个")

                    all_hyperedges = cyclic + functional + specific
                    covered_atoms = set()
                    for he in all_hyperedges:
                        covered_atoms.update(he)

                    covered_count = len(covered_atoms)
                    coverage_ratio = covered_count / num_atoms if num_atoms > 0 else 0.0

                    print(f"      超边包含原子数: {covered_count}/{num_atoms} ({coverage_ratio:.1%})")

                    if coverage_ratio < 1.0:
                        uncovered_atoms = set(range(num_atoms)) - covered_atoms
                        print(f"      未覆盖原子索引: {sorted(uncovered_atoms)}")

                print(f"\n【目标域所有分子信息】")

                node_counts_tgt = batch_t[0].batch_num_nodes().tolist()
                for idx, sm in enumerate(preprocessed_smiles_tgt):
                    mol = Chem.MolFromSmiles(sm)
                    num_atoms = mol.GetNumAtoms() if mol else 0

                    start_idx = sum(node_counts_tgt[:idx])
                    end_idx = start_idx + node_counts_tgt[idx]

                    mol_hyperedges = []
                    mol_hyperedge_types = []
                    for he, htype in zip(hyperedges_list_t, hyperedge_types_t):
                        if all(start_idx <= v < end_idx for v in he):
                            local_he = [v - start_idx for v in he]
                            mol_hyperedges.append(local_he)
                            mol_hyperedge_types.append(htype)

                    cyclic = [he for he, ht in zip(mol_hyperedges, mol_hyperedge_types) if ht == 0]
                    functional = [he for he, ht in zip(mol_hyperedges, mol_hyperedge_types) if ht == 1]
                    specific = [he for he, ht in zip(mol_hyperedges, mol_hyperedge_types) if ht == 2]
                    
                    print(f"  [{idx:2d}] SMILES: {sm}")
                    print(f"      原子数: {num_atoms}")
                    print(f"      环超边: {len(cyclic)}个")
                    if cyclic:
                        print(f"        环超边大小: {[len(he) for he in cyclic]}")
                        print(f"        环超边列表: {cyclic}")
                    print(f"      官能团超边: {len(functional)}个")
                    print(f"      特定原子超边: {len(specific)}个")

                    all_hyperedges = cyclic + functional + specific
                    covered_atoms = set()
                    for he in all_hyperedges:
                        covered_atoms.update(he)

                    covered_count = len(covered_atoms)
                    coverage_ratio = covered_count / num_atoms if num_atoms > 0 else 0.0

                    print(f"      超边包含原子数: {covered_count}/{num_atoms} ({coverage_ratio:.1%})")

                    if coverage_ratio < 1.0:
                        uncovered_atoms = set(range(num_atoms)) - covered_atoms
                        print(f"      未覆盖原子索引: {sorted(uncovered_atoms)}")
                
                print(f"\n【错误信息】")
                print(f"错误类型: {type(e).__name__}")
                print(f"错误消息: {str(e)}")
                print("=" * 80)
                raise e
            self.optim.step()
            self.optim_da.step()
            loss_value, model_value, bce_raw, pairwise_value, tgt_value, da_value = \
                self._metric_values(loss, model_loss, bce_metric, pairwise_loss, tgt_bce, da_loss)
            model_loss_raw = bce_raw
            if self.pairwise_weight > 0:
                model_loss_raw += self.pairwise_weight * pairwise_value
            total_loss_epoch += loss_value
            model_loss_epoch += model_loss_raw
            bce_loss_epoch += bce_raw
            pairwise_loss_epoch += pairwise_value
            tgt_bce_epoch += tgt_value
            if self.experiment:
                self.experiment.log_metric("train_step model loss", model_value, step=self.step)
                self.experiment.log_metric("train_step total loss", loss_value, step=self.step)
            if self.current_epoch >= self.da_init_epoch:
                da_loss_epoch += da_value
                if self.experiment:
                    self.experiment.log_metric("train_step da loss", da_value, step=self.step)
        total_loss_epoch = total_loss_epoch / num_batches
        model_loss_epoch = model_loss_epoch / num_batches
        da_loss_epoch = da_loss_epoch / num_batches
        bce_loss_epoch = bce_loss_epoch / num_batches
        tgt_bce_epoch = tgt_bce_epoch / num_batches
        pairwise_loss_epoch = pairwise_loss_epoch / num_batches
        if self.current_epoch < self.da_init_epoch:
            print('Training at Epoch ' + str(self.current_epoch) + ' with model training loss ' + str(total_loss_epoch)
                  + (', Pairwise loss ' + str(pairwise_loss_epoch) if self.pairwise_weight > 0 else ''))
        else:
            print('Training at Epoch ' + str(self.current_epoch) + ' model training loss ' + str(model_loss_epoch)
                  + ", da loss " + str(da_loss_epoch) + ", total training loss " + str(
                total_loss_epoch) + ", DA lambda " +
                  str(epoch_lamb_da)
                  + (', Pairwise loss ' + str(pairwise_loss_epoch) if self.pairwise_weight > 0 else ''))

        self.train_pairwise_loss_epoch.append(pairwise_loss_epoch if self.pairwise_weight > 0 else 0.0)
        return total_loss_epoch, model_loss_epoch, da_loss_epoch, epoch_lamb_da, bce_loss_epoch, tgt_bce_epoch, pairwise_loss_epoch

    def test(self, dataloader="test"):
        test_loss = 0
        y_label, y_pred = [], []
        test_drug_features, test_protein_features, val_drug_features, val_protein_features = [], [], [], []
        if dataloader == "test":
            data_loader = self.test_dataloader
        elif dataloader == "val":
            data_loader = self.val_dataloader
        else:
            raise ValueError(f"Error key value {dataloader}")
        num_batches = len(data_loader)
        with torch.no_grad():
            self.model.eval()
            for i, (v_d, raw_smiles, preprocessed_smiles, sm, v_p, esm, labels, hyperedges_list, hyperedge_types, bond_feats) in enumerate(data_loader):
                esm = self._prepare_esm(esm)
                v_d, v_p, labels = v_d.to(self.device), v_p.to(self.device), labels.float().to(self.device)
                device = self.device

                if dataloader == "val":
                    v_d, v_p, f, score = self.model(
                        v_d, sm.to(self.device), v_p, esm,
                        hyperedges_list, hyperedge_types, device,
                    )
                    # val_drug_features.append(v_d)
                    # val_protein_features.append(v_p)
                elif dataloader == "test":
                    v_d, v_p, f, score = self.best_model(
                        v_d, sm.to(self.device), v_p, esm,
                        hyperedges_list, hyperedge_types, device,
                    )
                    # test_drug_features.append(v_d)
                    # test_protein_features.append(v_p)
                if self.n_class == 1:
                    weights = torch.tensor([0.3 if label == 1 else 0.7 for label in labels])
                    weights = weights.to(self.device)
                    n, loss = binary_cross_entropy(score, labels, label_smoothing=0.0)
                else:
                    n, loss = cross_entropy_logits(score, labels, label_smoothing=0.0)
                batch_values = torch.cat((loss.detach().reshape(1), labels.reshape(-1), n.reshape(-1))).cpu().tolist()
                batch_size = labels.numel()
                test_loss += batch_values[0]
                y_label.extend(batch_values[1:1 + batch_size])
                y_pred.extend(batch_values[1 + batch_size:])
        auroc = roc_auc_score(y_label, y_pred)
        auprc = average_precision_score(y_label, y_pred)
        test_loss = test_loss / num_batches

        if dataloader == "test":
            fpr, tpr, thresholds = roc_curve(y_label, y_pred)
            prec, recall, _ = precision_recall_curve(y_label, y_pred)
            # ROC returns rates, not counts. Precision must account for the
            # number of positive and negative samples: TP / (TP + FP).
            labels_array = np.asarray(y_label)
            tp = tpr * np.sum(labels_array == 1)
            fp = fpr * np.sum(labels_array == 0)
            precision = np.divide(
                tp,
                tp + fp,
                out=np.zeros_like(tp, dtype=float),
                where=(tp + fp) != 0,
            )
            f1 = 2 * precision * tpr / (tpr + precision + 0.00001)
            thred_optim = thresholds[5:][np.argmax(f1[5:])]
            y_pred_s = [1 if i else 0 for i in (y_pred >= thred_optim)]
            cm1 = confusion_matrix(y_label, y_pred_s)
            accuracy = (cm1[0, 0] + cm1[1, 1]) / sum(sum(cm1))
            sensitivity = cm1[1, 1] / (cm1[1, 0] + cm1[1, 1])
            specificity = cm1[0, 0] / (cm1[0, 0] + cm1[0, 1])
            if self.experiment:
                self.experiment.log_curve("test_roc curve", fpr, tpr)
                self.experiment.log_curve("test_pr curve", recall, prec)
            precision1 = precision_score(y_label, y_pred_s)
            return auroc, auprc, np.max(f1[
                                        5:]), sensitivity, specificity, accuracy, test_loss, thred_optim, precision1, cm1, y_pred, thred_optim, y_pred
        else:
            return auroc, auprc, test_loss
