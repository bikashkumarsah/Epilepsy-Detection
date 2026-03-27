"""
Parse result files and extract structured performance data
"""
import json
import re
from datetime import datetime
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent
PATIENT_RESULTS_FILE = PROJECT_ROOT / 'result.txt'
GENERALIZED_RESULTS_FILE = PROJECT_ROOT / 'generalized_result.txt'
RESULTS_JSON_FILE = BACKEND_DIR / 'results.json'

def parse_patient_specific_results(file_path=PATIENT_RESULTS_FILE):
    """Parse patient-specific training results from result.txt"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
    except:
        return None
    
    # Extract individual patient results
    patient_results = []
    patient_pattern = r'📊 Evaluation for patient (chb\d+)\s*-+\s*Segment-based Metrics:\s*- Accuracy:\s*([\d.]+)%\s*- Sensitivity:\s*([\d.]+)%.*?- Specificity:\s*([\d.]+)%.*?Event-based Metrics.*?- Sensitivity:\s*([\d.]+)%.*?(\d+/\d+).*?- False Detection Rate.*?:\s*([\d.]+)\s*/\s*hour\s*- Mean Latency:\s*([\d.]+)\s*seconds'
    
    matches = re.findall(patient_pattern, content, re.DOTALL)
    
    for match in matches:
        patient_id, accuracy, sensitivity, specificity, event_sens, seizures, fdr, latency = match
        seizures_detected, total_seizures = seizures.split('/')
        
        patient_results.append({
            'patient': patient_id,
            'accuracy': float(accuracy),
            'sensitivity': float(sensitivity),
            'specificity': float(specificity),
            'event_sensitivity': float(event_sens),
            'seizures_detected': int(seizures_detected),
            'total_seizures': int(total_seizures),
            'fdr': float(fdr),
            'latency': float(latency)
        })
    
    # Extract overall metrics
    overall_pattern = r'📊 FINAL EVALUATION ACROSS ALL TESTED FOLDS.*?Segment-based Metrics:\s*- Accuracy:\s*([\d.]+)%\s*- Sensitivity:\s*([\d.]+)%.*?- Specificity:\s*([\d.]+)%.*?Event-based Metrics.*?- Sensitivity:\s*([\d.]+)%.*?(\d+/\d+).*?- False Detection Rate.*?:\s*([\d.]+)\s*/\s*hour\s*- Mean Latency:\s*([\d.]+)\s*seconds'
    
    overall_match = re.search(overall_pattern, content, re.DOTALL)
    
    overall_metrics = None
    if overall_match:
        accuracy, sensitivity, specificity, event_sens, seizures, fdr, latency = overall_match.groups()
        seizures_detected, total_seizures = seizures.split('/')
        
        overall_metrics = {
            'overall_accuracy': float(accuracy),
            'overall_sensitivity': float(sensitivity),
            'overall_specificity': float(specificity),
            'overall_event_sensitivity': float(event_sens),
            'seizures_detected': int(seizures_detected),
            'total_seizures': int(total_seizures),
            'overall_fdr': float(fdr),
            'mean_latency': float(latency)
        }
    
    return {
        'patient_results': patient_results,
        'overall_metrics': overall_metrics,
        'type': 'patient_specific'
    }

def parse_generalized_results(file_path=GENERALIZED_RESULTS_FILE):
    """Parse generalized training results from generalized_result.txt"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
    except:
        return None
    
    # Extract training and test subjects
    train_pattern = r'Training subjects: \[(.*?)\]'
    test_pattern = r'Testing\s+subjects: \[(.*?)\]'
    
    train_match = re.search(train_pattern, content)
    test_match = re.search(test_pattern, content)
    
    train_subjects = []
    test_subjects = []
    
    if train_match:
        train_subjects = [s.strip().strip("'") for s in train_match.group(1).split(',')]
    if test_match:
        test_subjects = [s.strip().strip("'") for s in test_match.group(1).split(',')]
    
    # Extract performance metrics
    metrics_pattern = r'Segment-based Metrics:\s*Accuracy:\s*([\d.]+)%\s*Sensitivity:\s*([\d.]+)%.*?Specificity:\s*([\d.]+)%.*?Event-based Metrics.*?Sensitivity:\s*([\d.]+)%.*?(\d+/\d+).*?FDR:\s*([\d.]+)\s*/\s*hour\s*Mean Latency:\s*([\d.]+)\s*seconds'
    
    metrics_match = re.search(metrics_pattern, content, re.DOTALL)
    
    if metrics_match:
        accuracy, sensitivity, specificity, event_sens, seizures, fdr, latency = metrics_match.groups()
        seizures_detected, total_seizures = seizures.split('/')
        
        return {
            'train_subjects': train_subjects,
            'test_subjects': test_subjects,
            'accuracy': float(accuracy),
            'sensitivity': float(sensitivity),
            'specificity': float(specificity),
            'event_sensitivity': float(event_sens),
            'seizures_detected': int(seizures_detected),
            'total_seizures': int(total_seizures),
            'fdr': float(fdr),
            'latency': float(latency),
            'type': 'generalized'
        }
    
    return None

def generate_results_json():
    """Generate JSON file with parsed results for frontend consumption"""
    patient_specific = parse_patient_specific_results()
    generalized = parse_generalized_results()
    
    results = {
        'patient_specific': patient_specific,
        'generalized': generalized,
        'last_updated': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    }
    
    # Save to JSON file
    with open(RESULTS_JSON_FILE, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)
    
    return results

if __name__ == '__main__':
    results = generate_results_json()
    print("Results parsed and saved to results.json")
    
    if results['patient_specific']:
        print(f"Patient-specific: {len(results['patient_specific']['patient_results'])} patients")
        print(f"Overall accuracy: {results['patient_specific']['overall_metrics']['overall_accuracy']}%")
    
    if results['generalized']:
        print(f"Generalized: {len(results['generalized']['train_subjects'])} train subjects")
        print(f"Accuracy: {results['generalized']['accuracy']}%") 