from __future__ import annotations

import csv
from pathlib import Path

import requests


OUT_DIR = Path(r"D:\capstone\capstone\paper\overleaf_thesis\reference_pdfs")
MANIFEST = OUT_DIR / "download_manifest.csv"


REFERENCES = [
    {
        "key": "li2020wlasl",
        "title": "WLASL paper",
        "url": "https://openaccess.thecvf.com/content_WACV_2020/papers/Li_Word-level_Deep_Sign_Language_Recognition_from_Video_A_New_Large-scale_WACV_2020_paper.pdf",
        "source": "CVF Open Access",
    },
    {
        "key": "joze2019msasl",
        "title": "MS-ASL paper",
        "url": "https://www.microsoft.com/applied-sciences/uploads/publications/3/ms-asl.pdf",
        "source": "Microsoft Research",
    },
    {
        "key": "duarte2021how2sign",
        "title": "How2Sign paper",
        "url": "https://openaccess.thecvf.com/content/CVPR2021/papers/Duarte_How2Sign_A_Large-Scale_Multimodal_Dataset_for_Continuous_American_Sign_Language_CVPR_2021_paper.pdf",
        "source": "CVF Open Access",
    },
    {
        "key": "forster2012phoenix",
        "title": "RWTH-PHOENIX-Weather paper",
        "url": "http://www.lrec-conf.org/proceedings/lrec2012/pdf/844_Paper.pdf",
        "source": "LREC Proceedings",
    },
    {
        "key": "ardila2020commonvoice",
        "title": "Common Voice paper",
        "url": "https://aclanthology.org/2020.lrec-1.520.pdf",
        "source": "ACL Anthology",
    },
    {
        "key": "panayotov2015librispeech",
        "title": "LibriSpeech paper",
        "url": "https://danielpovey.com/files/2015_icassp_librispeech.pdf",
        "source": "Daniel Povey",
    },
    {
        "key": "radford2022whisper",
        "title": "Whisper paper",
        "url": "https://arxiv.org/pdf/2212.04356.pdf",
        "source": "arXiv",
    },
    {
        "key": "tong2022videomae",
        "title": "VideoMAE paper",
        "url": "https://arxiv.org/pdf/2203.12602.pdf",
        "source": "arXiv",
    },
    {
        "key": "he2016resnet",
        "title": "ResNet paper",
        "url": "https://www.cv-foundation.org/openaccess/content_cvpr_2016/papers/He_Deep_Residual_Learning_CVPR_2016_paper.pdf",
        "source": "CVF Open Access",
    },
    {
        "key": "lugaresi2019mediapipe",
        "title": "MediaPipe framework paper",
        "url": "https://arxiv.org/pdf/1906.08172.pdf",
        "source": "arXiv",
    },
    {
        "key": "zhang2020mediapipehands",
        "title": "MediaPipe Hands paper",
        "url": "https://arxiv.org/pdf/2006.10214.pdf",
        "source": "arXiv",
    },
    {
        "key": "grishchenko2022blazepose",
        "title": "BlazePose GHUM Holistic paper",
        "url": "https://arxiv.org/pdf/2206.11678.pdf",
        "source": "arXiv",
    },
    {
        "key": "breiman2001randomforest",
        "title": "Random Forests paper",
        "url": "https://www.stat.berkeley.edu/~breiman/randomforest2001.pdf",
        "source": "UC Berkeley",
    },
    {
        "key": "desisto2022challenges",
        "title": "Sign language dataset challenges paper",
        "url": "https://aclanthology.org/2022.lrec-1.264.pdf",
        "source": "ACL Anthology",
    },
    {
        "key": "kezar2023phonology",
        "title": "Improving Sign Recognition with Phonology",
        "url": "https://aclanthology.org/2023.eacl-main.200.pdf",
        "source": "ACL Anthology",
    },
    {
        "key": "vaswani2017attention",
        "title": "Attention Is All You Need",
        "url": "https://papers.nips.cc/paper_files/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf",
        "source": "NeurIPS",
    },
    {
        "key": "madhiarasan2022review",
        "title": "Comprehensive review of sign language recognition",
        "url": "https://arxiv.org/pdf/2204.03328.pdf",
        "source": "arXiv",
    },
    {
        "key": "bragg2019interdisciplinary",
        "title": "Interdisciplinary perspective on sign language processing",
        "url": "https://arxiv.org/pdf/1908.08597.pdf",
        "source": "arXiv",
    },
    {
        "key": "forster2014phoenixext",
        "title": "RWTH-PHOENIX extension paper",
        "url": "http://www.lrec-conf.org/proceedings/lrec2014/pdf/585_Paper.pdf",
        "source": "LREC Proceedings",
    },
    {
        "key": "cao2017openpose",
        "title": "OpenPose paper",
        "url": "https://openaccess.thecvf.com/content_cvpr_2017/papers/Cao_Realtime_Multi-Person_2D_CVPR_2017_paper.pdf",
        "source": "CVF Open Access",
    },
    {
        "key": "carreira2017i3d",
        "title": "I3D paper",
        "url": "https://openaccess.thecvf.com/content_cvpr_2017/papers/Carreira_Quo_Vadis_Action_CVPR_2017_paper.pdf",
        "source": "CVF Open Access",
    },
    {
        "key": "feichtenhofer2019slowfast",
        "title": "SlowFast paper",
        "url": "https://openaccess.thecvf.com/content_ICCV_2019/papers/Feichtenhofer_SlowFast_Networks_for_Video_Recognition_ICCV_2019_paper.pdf",
        "source": "CVF Open Access",
    },
    {
        "key": "yan2018stgcn",
        "title": "ST-GCN paper",
        "url": "https://arxiv.org/pdf/1801.07455.pdf",
        "source": "arXiv",
    },
    {
        "key": "camgoz2018nslt",
        "title": "Neural Sign Language Translation paper",
        "url": "https://openaccess.thecvf.com/content_cvpr_2018/papers/Camgoz_Neural_Sign_Language_CVPR_2018_paper.pdf",
        "source": "CVF Open Access",
    },
    {
        "key": "camgoz2020slttransformer",
        "title": "Sign Language Transformers paper",
        "url": "https://openaccess.thecvf.com/content_CVPR_2020/papers/Camgoz_Sign_Language_Transformers_Joint_End-to-End_Sign_Language_Recognition_and_Translation_CVPR_2020_paper.pdf",
        "source": "CVF Open Access",
    },
    {
        "key": "yin2020stmc",
        "title": "STMC-Transformer paper",
        "url": "https://aclanthology.org/2020.coling-main.525.pdf",
        "source": "ACL Anthology",
    },
    {
        "key": "saunders2020progressive",
        "title": "Progressive Transformers for Sign Language Production",
        "url": "https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123560664.pdf",
        "source": "ECCV Open Access",
    },
    {
        "key": "stoll2020text2sign",
        "title": "Text2Sign paper",
        "url": "https://cihancamgoz.com/pub/stoll2020ijcv.pdf",
        "source": "Author website",
    },
    {
        "key": "shen2018tacotron2",
        "title": "Tacotron 2 paper",
        "url": "https://arxiv.org/pdf/1712.05884.pdf",
        "source": "arXiv",
    },
    {
        "key": "ren2020fastspeech2",
        "title": "FastSpeech 2 paper",
        "url": "https://arxiv.org/pdf/2006.04558.pdf",
        "source": "arXiv",
    },
    {
        "key": "zhou2023gfslt",
        "title": "Gloss-free sign language translation paper",
        "url": "https://openaccess.thecvf.com/content/ICCV2023/papers/Zhou_Gloss-Free_Sign_Language_Translation_Improving_from_Visual-Language_Pretraining_ICCV_2023_paper.pdf",
        "source": "CVF Open Access",
    },
]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    session = requests.Session()
    session.headers.update({"User-Agent": "Mozilla/5.0 Codex thesis downloader"})

    for ref in REFERENCES:
        dst = OUT_DIR / f"{ref['key']}.pdf"
        status = "ok"
        size = 0
        error = ""
        try:
            r = session.get(ref["url"], timeout=120, allow_redirects=True)
            r.raise_for_status()
            content_type = (r.headers.get("Content-Type") or "").lower()
            if "pdf" not in content_type and not r.content.startswith(b"%PDF"):
                raise RuntimeError(f"unexpected content type: {content_type or 'unknown'}")
            dst.write_bytes(r.content)
            size = dst.stat().st_size
        except Exception as exc:
            status = "failed"
            error = str(exc)
        rows.append(
            {
                "key": ref["key"],
                "title": ref["title"],
                "source": ref["source"],
                "url": ref["url"],
                "status": status,
                "size_bytes": size,
                "local_path": str(dst if status == "ok" else ""),
                "error": error,
            }
        )

    with MANIFEST.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["key", "title", "source", "url", "status", "size_bytes", "local_path", "error"],
        )
        writer.writeheader()
        writer.writerows(rows)

    ok = sum(1 for row in rows if row["status"] == "ok")
    print(f"Downloaded {ok}/{len(rows)} references to {OUT_DIR}")


if __name__ == "__main__":
    main()
