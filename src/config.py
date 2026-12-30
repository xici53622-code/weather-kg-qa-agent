import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
ONTOLOGY_PATH = DATA_DIR / "weather_ontology.json"
CORPUS_PATH = DATA_DIR / "weather_corpus.json"
EVAL_PATH = DATA_DIR / "eval_questions.json"
ARTIFACTS_DIR = ROOT / "artifacts"

EMBEDDING_DIM = 32
TOP_K = 3
MAX_CONTEXT_TURNS = 6

# LLM 可插拔配置：未设置 API_KEY 时自动使用离线证据抽取式回答
# 默认 DeepSeek OpenAI 兼容接口；第三方中转网关请通过 WEATHER_LLM_BASE_URL 覆盖
LLM_API_KEY = os.getenv("WEATHER_LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY", "")
LLM_BASE_URL = os.getenv("WEATHER_LLM_BASE_URL", "https://api.deepseek.com/v1")
LLM_MODEL = os.getenv("WEATHER_LLM_MODEL", "deepseek-chat")
LLM_TIMEOUT = 30
