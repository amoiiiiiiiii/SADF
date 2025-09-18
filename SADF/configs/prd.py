class Param:
    def __init__(self, args):
        self.common_param = self._get_common_parameters(args)
        self.hyper_param = self._get_hyper_parameters(args)

    def _get_common_parameters(self, args):
        common_parameters = {
            'padding_mode': 'zero',
            'padding_loc': 'end',
            'need_aligned': False,
            'eval_monitor': 'f1',
            'train_batch_size': 16,
            'eval_batch_size': 8,
            'test_batch_size': 8,
            'wait_patience': 8
        }
        return common_parameters

    def _get_hyper_parameters(self, args):
        hyper_parameters = {
            'num_train_epochs': 100,
            'lr': 2.5e-5,
            'weight_decay': 0.3,
            'factor': 0.3,
            'grad_clip': -1.0,
            'dst_feature_dims': 1024,

        }
        return hyper_parameters
