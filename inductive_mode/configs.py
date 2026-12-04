from yacs.config import CfgNode as CN
from pathlib import Path

_C = CN()

# Drug feature extractor
_C.DRUG = CN()
_C.DRUG.NODE_IN_FEATS = 75

_C.DRUG.PADDING = True

_C.DRUG.HIDDEN_LAYERS = [128, 128]
_C.DRUG.NODE_IN_EMBEDDING = 128
_C.DRUG.MAX_NODES = 130

# HGCN configuration
_C.DRUG.USE_HYPERGRAPH = True  # False selects ordinary GCN
_C.DRUG.AGGR_TYPE = 'mean'  # mean, sum, max

_C.DRUG.USE_HYPEREDGE_FEAT = True

# Hypergraph construction configuration
_C.DRUG.ENABLE_CYCLIC_HYPEREDGES = True  # Ring hyperedges

_C.DRUG.ENABLE_FUNCTIONAL_HYPEREDGES = True  # Functional-group hyperedges

_C.DRUG.ENABLE_FUNCTIONAL_ENV_HYPEREDGES = True  # Atom-centered hyperedges (remaining carbon atoms and their immediate neighbors)
_C.DRUG.TARGET_ATOMS = ['C', 'N', 'O', 'S', 'P']  # Build hyperedges only for carbon atoms outside rings and functional groups.

# config.DEBUG = False

# Protein feature extractor
_C.PROTEIN = CN()
_C.PROTEIN.NUM_FILTERS = [128, 128, 128]
_C.PROTEIN.KERNEL_SIZE = [3, 6, 9]
_C.PROTEIN.EMBEDDING_DIM = 128
_C.PROTEIN.PADDING = True

# BCN setting
_C.FUSION = CN()
_C.FUSION.USE = True  # ChemBERTa/ESM feature fusion; False keeps HGCN/CNN only

_C.BCN = CN()
_C.BCN.HEADS = 2
_C.BCN.USE = True  # False replaces BAN with masked mean pooling + concatenation

# MLP decoder
_C.DECODER = CN()
_C.DECODER.NAME = "MLP"
_C.DECODER.IN_DIM = 256
_C.DECODER.HIDDEN_DIM = 512
_C.DECODER.OUT_DIM = 128
_C.DECODER.BINARY = 1

# SOLVER
_C.SOLVER = CN()
_C.SOLVER.MAX_EPOCH = 100
_C.SOLVER.BATCH_SIZE = 64 #64
_C.SOLVER.NUM_WORKERS = 0
_C.SOLVER.LR = 1e-3
_C.SOLVER.DA_LR = 5e-5
_C.SOLVER.SEED = 2064
_C.SOLVER.EARLY_STOPPING_ENABLED = False
_C.SOLVER.EARLY_STOPPING_PATIENCE = 5
_C.SOLVER.EARLY_STOPPING_MIN_DELTA = 0.01
_C.SOLVER.FOCAL_GAMMA = 0.0  # Focal Loss gamma, 0=disabled
_C.SOLVER.LABEL_SMOOTHING = 0.0
_C.SOLVER.CHEMBERTA_LR = 0.0  # ChemBERTa fine-tuning learning rate. Use 0 to freeze the encoder.
_C.SOLVER.PAIRWISE_RANKING_WEIGHT = 0.0  # Pairwise ranking loss weight. Use 0 to disable the loss.
_C.SOLVER.PAIRWISE_RANKING_MARGIN = 1  # Required margin between the scores of positive and negative pairs.

# RESULT
_C.RESULT = CN()
_C.RESULT.OUTPUT_DIR = "./inductive_mode/result"
_C.RESULT.SAVE_MODEL = True

# Domain adaptation
_C.DA = CN()
_C.DA.TASK = False
_C.DA.METHOD = "CDAN"
_C.DA.USE = False
_C.DA.INIT_EPOCH = 10
_C.DA.LAMB_DA = 1
_C.DA.RANDOM_LAYER = False
_C.DA.ORIGINAL_RANDOM = False
_C.DA.RANDOM_DIM = None
_C.DA.USE_ENTROPY = True
_C.DA.BETA = 0.5
_C.DA.MMD_SIGMA = 10.0   # RBF kernel bandwidth for MMD



def get_cfg_defaults():
    return _C.clone()


def load_run_config(mode, seed, config_path=None, output_path=None):
    # Data split mode and DA.USE are independent; both modes share this YAML.
    base_path = Path(__file__).with_name('HGNNBAN_DA.yaml')
    cfg = get_cfg_defaults()
    cfg.merge_from_file(str(base_path))
    if config_path:
        overrides = CN.load_cfg(Path(config_path).read_text(encoding='utf-8'))
        cfg.merge_from_other_cfg(overrides)
    cfg.SOLVER.SEED = seed
    cfg.RESULT.OUTPUT_DIR = output_path if output_path is not None else (
        cfg.RESULT.OUTPUT_DIR.replace('{seed}', str(seed))
    )
    cfg.freeze()
    return cfg, str(base_path)
