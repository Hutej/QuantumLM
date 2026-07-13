import os
import argparse
import time
from scripts.knowledge_units.orchestrator import Stage3DOrchestrator

def main():
    parser = argparse.ArgumentParser(description="QuantumLM Stage 3D: Knowledge Unit Builder")
    parser.add_argument("--corpus-dir", type=str, default="quantum_corpus", help="Path to corpus directory")
    parser.add_argument("--limit", type=int, default=0, help="Maximum number of documents to process (0 for all)")
    parser.add_argument("--dry-run", action="store_true", help="Run without saving outputs")
    
    args = parser.parse_args()
    
    ir_dir = os.path.join(args.corpus_dir, "processed", "ir")
    output_dir = os.path.join(args.corpus_dir, "processed", "knowledge_units")
    
    if not os.path.exists(ir_dir):
        print(f"Error: IR directory {ir_dir} does not exist.")
        return
        
    print("==================================================")
    print(" QuantumLM Stage 3D Knowledge Unit Builder")
    print(f" Target Dir: {ir_dir}")
    print(f" Output Dir: {output_dir}")
    print("==================================================")
    
    files = [os.path.join(ir_dir, f) for f in os.listdir(ir_dir) if f.endswith(".json")]
    if args.limit > 0:
        files = files[:args.limit]
        
    print(f" Documents:  {len(files)}")
    print("==================================================")
    
    config = {
        "pipeline_name": "Stage3D_KU_Builder",
        "version": "1.0.0"
    }
    
    orchestrator = Stage3DOrchestrator(config)
    
    start_time = time.time()
    success_count = 0
    total_kus = 0
    
    try:
        for i, file_path in enumerate(files):
            doc_id = os.path.basename(file_path).replace('.json', '')
            print(f"[{i+1}/{len(files)}] Processing {doc_id}...", end="", flush=True)
            
            result = orchestrator.process_document(file_path, output_dir, args.dry_run)
            
            if result.get("status") == "success":
                kus = result.get("metrics", {}).get("kus_generated", 0)
                total_kus += kus
                print(f" OK ({kus} KUs)")
                success_count += 1
            elif result.get("status") == "skipped":
                print(f" SKIPPED ({result.get('reason')})")
            else:
                print(" FAILED")
                print(result.get("failures"))
                
    except KeyboardInterrupt:
        print("\n\nProcess interrupted by user.")
        
    elapsed = time.time() - start_time
    print("==================================================")
    print(f" Completed in {elapsed:.2f}s")
    print(f" Success: {success_count} | Total KUs Generated: {total_kus}")
    print("==================================================")

if __name__ == "__main__":
    main()
