from data_loaders.get_data import get_dataset_loader
from utils.parser_util import generate_args
from utils.model_util import create_model_and_diffusion, load_saved_model
import os

# our version
def build_evaluators(opt):
    # TODO
    # load models from checkpoints
    pass

# our wrapper
class EvaluatorMDMWrapper(object):

    def __init__(self, dataset_name, model_name, device):
        # TODO
        # initialize dataloader, model, diffusion
        # get configs from parser_utils.py
        pass

    def sampling(self):
        # TODO
        # generate samples
        pass