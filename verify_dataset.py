import sys
from pathlib import Path
from src.inference import PestInferenceEngine
import json

def test_samples():
    engine = PestInferenceEngine("config.yaml")
    
    samples = [
        {
            "label": "Healthy",
            "path": "PlantVillage/Tomato_healthy/4959798b-5c9b-4f8e-b0a0-3778259614b1___CG1.JPG"
        },
        {
            "label": "Spider Mite",
            "path": "PlantVillage/Tomato_Spider_mites_Two_spotted_spider_mite/002835d1-c18e-4471-aa6e-8d8c29585e9b___Com.G_SpM_FL 8584.JPG"
        },
        {
            "label": "Healthy",
            "path": "PlantVillage/Tomato_healthy/000146ff-92a4-4db6-90ad-8fce2ae4fddd___GH_HL Leaf 259.1.JPG"
        }
    ]
    
    all_results = []
    print("\n--- AgroPest AI Dataset Verification Results ---")
    for sample in samples:
        try:
            result = engine.predict(sample['path'])
            result['ground_truth'] = sample['label']
            all_results.append(result)
        except Exception as e:
            print(f"Error processing {sample['path']}: {e}")
    
    with open("dataset_verification_results.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print("\n✅ Results saved to dataset_verification_results.json")
    print("\n-------------------------------------------------\n")

if __name__ == "__main__":
    test_samples()
