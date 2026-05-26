from datasets.aslcitizen_dataset import ASLCitizenDataset
from datasets.how2sign_dataset import How2SignDataset
from datasets.msasl_dataset import MSASLDataset
from datasets.speech_dataset import SpeechDataset
from datasets.wlasl_dataset import WLASLDataset


def build_dataset(name: str):
    mapping = {
        "wlasl": WLASLDataset,
        "aslcitizen": ASLCitizenDataset,
        "msasl": MSASLDataset,
        "speech": SpeechDataset,
        "how2sign": How2SignDataset,
    }
    if name not in mapping:
        raise ValueError(f"Unsupported dataset: {name}")
    return mapping[name]()
