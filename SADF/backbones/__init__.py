from .FusionNets.PRD import PRD

text_backbones_map = {
                    'bert-base-uncased': BERTEncoder
                }

methods_map = {
    'PRD': PRD,
}