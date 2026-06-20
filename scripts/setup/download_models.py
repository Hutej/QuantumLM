#!/usr/bin/env python3
"""
Offline Model Downloader for QuantumLM

Downloads all required models for the configured extraction pipeline
into a centralized offline directory to prevent runtime downloads.
Never uses system cache.
"""

import os
import yaml
import logging
from pathlib import Path

def setup_offline_environment(config_path: str, base_dir: Path):
    """Sets environment variables to redirect model downloads to project directory."""
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
        
    paths = config.get("paths", {})
    hf_home = base_dir / paths.get("hf_home", "models/huggingface")
    docling_home = base_dir / paths.get("docling_home", "models/docling")
    rapidocr_home = base_dir / paths.get("rapidocr_home", "models/rapidocr")
    
    # Create directories
    hf_home.mkdir(parents=True, exist_ok=True)
    docling_home.mkdir(parents=True, exist_ok=True)
    
    # Export environment variables for HuggingFace, Transformers, and Docling
    os.environ["HF_HOME"] = str(hf_home)
    os.environ["TRANSFORMERS_CACHE"] = str(hf_home)
    os.environ["DOCLING_ARTIFACTS_PATH"] = str(docling_home)
    
    return docling_home

def download_docling_models(docling_home: Path):
    """Triggers Docling's built-in model downloader to pull layout, table, and formula models."""
    logging.info(f"Downloading Docling models into: {docling_home}")
    try:
        from docling.utils.model_downloader import download_models
        # This function downloads all default artifacts needed by standard pipeline
        # We explicitly disable the default RapidOCR batch downloader because it forces Chinese models.
        success = download_models(output_dir=docling_home, with_rapidocr=False, force=False)
        if success:
            logging.info("Docling models successfully downloaded.")
        else:
            logging.warning("Docling model downloader returned False (models may already exist).")
    except ImportError as e:
        logging.error(f"Failed to import Docling model downloader: {e}")
        logging.error("Please ensure docling is installed (pip install docling).")
        raise
    except Exception as e:
        logging.error(f"An error occurred while downloading models: {e}")
        raise

def download_rapidocr_models(docling_home: Path):
    """Downloads ONLY the English RapidOCR models directly into Docling's expected path."""
    try:
        from docling.models.stages.ocr.rapid_ocr_model import RapidOcrModel
        rapidocr_dir = docling_home / "RapidOcr"
        for backend in ("onnxruntime", "torch"):
            logging.info(f"Downloading RapidOCR ({backend}, English) into: {rapidocr_dir}")
            
            max_retries = 5
            for attempt in range(max_retries):
                try:
                    RapidOcrModel.download_models(
                        backend=backend,
                        local_dir=rapidocr_dir,
                        force=False,
                        lang="english"
                    )
                    break
                except Exception as e:
                    logging.warning(f"Attempt {attempt+1}/{max_retries} failed: {e}")
                    if attempt == max_retries - 1:
                        raise
                    import time
                    time.sleep(2)
    except ImportError:
        logging.warning("RapidOCR not installed. Skipping OCR model download.")
    except Exception as e:
        logging.error(f"Failed to download RapidOCR models: {e}")
        raise

def main():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    
    base_dir = Path(__file__).resolve().parent.parent.parent
    config_path = base_dir / "config" / "extraction.yaml"
    
    if not config_path.exists():
        logging.error(f"Config file not found at {config_path}")
        return
        
    logging.info("="*60)
    logging.info("QuantumLM Offline Model Downloader")
    logging.info("="*60)
    
    docling_home = setup_offline_environment(config_path, base_dir)
    
    # Download models
    download_docling_models(docling_home)
    download_rapidocr_models(docling_home)
    
    logging.info("="*60)
    logging.info("Model download complete. The pipeline is now ready for offline execution.")
    logging.info("="*60)

if __name__ == "__main__":
    main()
