import os
import torch
import gin
from absl import app, flags, logging

FLAGS = flags.FLAGS
flags.DEFINE_string("ckpt_path", None, "Path to the saved model checkpoint")
flags.DEFINE_string("gin_config_file", None, "Path to the gin config file")
flags.DEFINE_integer("k_masked", 3, "Number of tail items to mask for occlusion test")

def main(argv):
    # 1. Parse Gin config just like main.py does
    if FLAGS.gin_config_file:
        gin.parse_config_file(FLAGS.gin_config_file)

    dataset_name = gin.query_parameter('train_fn.dataset_name')
    max_sequence_length = gin.query_parameter('train_fn.max_sequence_length')
    dataset_id = f'{dataset_name}-l{max_sequence_length}'
    cache_file_path = f'tmp/loaded/{dataset_id}.pt'

    logging.info(f"Looking for evaluation cache at {cache_file_path}...")
    if not os.path.exists(cache_file_path):
        raise FileNotFoundError(f"Cache file not found at {cache_file_path}. Run main.py once first to generate it!")

    # 2. Load eval_cache using the exact same method as main.py
    with open(cache_file_path, 'rb') as f:
        memory_dict = torch.load(f, weights_only=False)
        eval_cache = memory_dict['eval_cache']
    logging.info("Successfully loaded eval_cache!")

    # 3. Load Model Checkpoint
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"Loading checkpoint from {FLAGS.ckpt_path}...")
    checkpoint = torch.load(FLAGS.ckpt_path, map_location=device, weights_only=False)
    
    # Handle state dict vs full model object
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    elif isinstance(checkpoint, dict) and "model" in checkpoint:
        model = checkpoint["model"]
    else:
        state_dict = checkpoint

    logging.info("Checkpoint loaded. Ready to probe evaluation tensors.")

if __name__ == "__main__":
    app.run(main)