# config.py

config = {
  "name": "Meta-Llama-3.1-8B-Instruct-Q4_K_M",
  "load_params": {
    "n_ctx": 8192,
    "n_batch": 512,
    "n_gpu_layers": -1,
    "f16_kv": True,
    "use_mmap": True,
    "use_mlock": False,
    "seed": -1,
    "main_gpu": 0,
    "n_threads": 4,
    "verbose": False
  },
  "inference_params": {
    "temperature": 0.7,
    "top_p": 0.95,
    "top_k": 40,
    "min_p": 0.05,

    "repeat_penalty": 1.1,
    "repeat_last_n": 64,        # se NON supportato, verrà ignorato automaticamente
    "frequency_penalty": 0.0,
    "presence_penalty": 0.0,

    "typical_p": 1.0,
    "tfs_z": 1.0,
    "mirostat": 0,

    "penalize_nl": True
  }
}
