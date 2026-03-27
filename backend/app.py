"""
Flask backend for the EEG epilepsy detection system.
"""

import glob
import json
import os
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

import torch
from flask import Flask, jsonify, request, send_file
from flask_cors import CORS
from werkzeug.utils import secure_filename

BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent

app = Flask(__name__)
CORS(app)

# Configuration
UPLOAD_FOLDER = BACKEND_DIR / 'uploads'
RESULTS_FOLDER = BACKEND_DIR / 'results'
RESULTS_JSON = BACKEND_DIR / 'results.json'
MODELS_FOLDER = PROJECT_ROOT / 'trained_models'
ANALYSIS_FOLDER = PROJECT_ROOT / 'analysis_results'
DATA_DIR = PROJECT_ROOT / 'chb-mit-scalp-eeg-database-1.0.0'

for folder in [UPLOAD_FOLDER, RESULTS_FOLDER]:
    folder.mkdir(exist_ok=True)

# Global variables to track running jobs
running_jobs = {}
job_results = {}

class JobStatus:
    def __init__(self, job_id, job_type, status='running'):
        self.job_id = job_id
        self.job_type = job_type
        self.status = status
        self.progress = 0
        self.logs = []
        self.result = None
        self.start_time = datetime.now()
        self.end_time = None

def load_results_data():
    """Load parsed results from JSON file"""
    try:
        with open(RESULTS_JSON, 'r', encoding='utf-8') as f:
            return json.load(f)
    except:
        return None

def run_training_job(job_id, training_type, subjects, params):
    """Run training in background thread."""
    job = running_jobs[job_id]
    try:
        if training_type == 'patient_specific':
            # Run patient-specific training
            cmd = [sys.executable, str(PROJECT_ROOT / 'main.py')]
        else:
            # Run generalized training
            train_subjects = ','.join(subjects['train'])
            test_subjects = ','.join(subjects['test']) if subjects.get('test') else None
            
            cmd = [sys.executable, str(PROJECT_ROOT / 'generalized_train.py'), '--train', train_subjects]
            if test_subjects:
                cmd.extend(['--test', test_subjects])
            
            # Add optional parameters
            if params.get('epochs'):
                cmd.extend(['--epochs', str(params['epochs'])])
            if params.get('lr'):
                cmd.extend(['--lr', str(params['lr'])])
            if params.get('ratio'):
                cmd.extend(['--ratio', str(params['ratio'])])
            if params.get('alpha'):
                cmd.extend(['--alpha', str(params['alpha'])])
            if params.get('gamma'):
                cmd.extend(['--gamma', str(params['gamma'])])
        
        # Execute training
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=PROJECT_ROOT,
        )
        
        # Monitor progress
        for line in iter(process.stdout.readline, ''):
            job.logs.append(line.strip())
            if 'Epoch' in line:
                # Extract progress from epoch info
                try:
                    epoch_info = line.split('/')
                    if len(epoch_info) >= 2:
                        current = int(epoch_info[0].split()[-1])
                        total = int(epoch_info[1].split()[0])
                        job.progress = int((current / total) * 100)
                except:
                    pass
        
        process.wait()
        
        if process.returncode == 0:
            job.status = 'completed'
            job.result = {'success': True, 'message': 'Training completed successfully'}
        else:
            job.status = 'failed'
            job.result = {'success': False, 'error': process.stderr.read()}
            
    except Exception as e:
        job.status = 'failed'
        job.result = {'success': False, 'error': str(e)}
    
    job.end_time = datetime.now()

@app.route('/api/results/performance', methods=['GET'])
def get_performance_results():
    """Get real performance results from parsed data."""
    results_data = load_results_data()
    if not results_data:
        return jsonify({'error': 'No results data available'}), 404
    
    return jsonify(results_data)

@app.route('/api/subjects', methods=['GET'])
def get_subjects():
    """Get list of available subjects with their files."""
    try:
        subjects = []
        if os.path.exists(DATA_DIR):
            for i in range(1, 25):
                subject_id = f"chb{str(i).zfill(2)}"
                subject_path = os.path.join(DATA_DIR, subject_id)
                if os.path.exists(subject_path):
                    # Get all EDF files for this subject
                    edf_files = []
                    for file in os.listdir(subject_path):
                        if file.endswith('.edf'):
                            file_path = os.path.join(subject_path, file)
                            size = os.path.getsize(file_path)
                            
                            # Check if file has seizures
                            seizure_file = f"{file}.seizures"
                            has_seizures = os.path.exists(os.path.join(subject_path, seizure_file))
                            
                            edf_files.append({
                                'filename': file,
                                'size': size,
                                'has_seizures': has_seizures,
                                'path': os.path.join(subject_id, file)
                            })
                    
                    edf_files.sort(key=lambda x: x['filename'])
                    
                    subjects.append({
                        'id': subject_id,
                        'name': f"Subject {i}",
                        'files_count': len(edf_files),
                        'files': edf_files,
                        'has_data': len(edf_files) > 0
                    })
        return jsonify({'subjects': subjects})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/models', methods=['GET'])
def get_models():
    """Get list of trained models."""
    try:
        models = []
        if os.path.exists(MODELS_FOLDER):
            for model_file in glob.glob(os.path.join(MODELS_FOLDER, "*.pth")):
                model_name = os.path.basename(model_file)
                stat = os.stat(model_file)
                models.append({
                    'name': model_name,
                    'size': stat.st_size,
                    'created': datetime.fromtimestamp(stat.st_ctime).isoformat(),
                    'type': 'generalized' if 'generalized' in model_name else 'patient_specific'
                })
        return jsonify({'models': models})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/train', methods=['POST'])
def start_training():
    """Start training job."""
    try:
        data = request.json
        job_id = str(uuid.uuid4())
        training_type = data.get('type', 'generalized')
        subjects = data.get('subjects', {})
        params = data.get('parameters', {})
        
        # Create job
        job = JobStatus(job_id, f"{training_type}_training")
        running_jobs[job_id] = job
        
        # Start training in background
        thread = threading.Thread(
            target=run_training_job,
            args=(job_id, training_type, subjects, params)
        )
        thread.start()
        
        return jsonify({
            'job_id': job_id,
            'status': 'started',
            'message': f'{training_type.title()} training job started'
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/jobs/<job_id>', methods=['GET'])
def get_job_status(job_id):
    """Get job status and progress."""
    if job_id not in running_jobs:
        return jsonify({'error': 'Job not found'}), 404
    
    job = running_jobs[job_id]
    return jsonify({
        'job_id': job_id,
        'type': job.job_type,
        'status': job.status,
        'progress': job.progress,
        'logs': job.logs[-50:],  # Last 50 log lines
        'result': job.result,
        'start_time': job.start_time.isoformat(),
        'end_time': job.end_time.isoformat() if job.end_time else None
    })

@app.route('/api/analyze', methods=['POST'])
def start_analysis():
    """Start analysis job for individual files."""
    try:
        data = request.json
        subject_id = data.get('subject_id')
        file_path = data.get('file_path')  # New: specific file path
        analysis_type = data.get('analysis_type', 'both')  # 'window', 'timeline', or 'both'
        
        if not subject_id:
            return jsonify({'error': 'Subject ID required'}), 400
            
        if not file_path:
            return jsonify({'error': 'File path required'}), 400
        
        # Stop any running analysis jobs to prevent conflicts
        for job_id, job in list(running_jobs.items()):
            if job.job_type == 'analysis' and job.status == 'running':
                job.status = 'cancelled'
                job.end_time = datetime.now()
                print(f"Cancelled previous analysis job: {job_id}")
        
        job_id = str(uuid.uuid4())
        
        def run_analysis():
            job = JobStatus(job_id, 'analysis')
            running_jobs[job_id] = job
            
            try:
                # Change to project root directory before running analysis
                original_cwd = os.getcwd()
                project_root = str(PROJECT_ROOT)
                
                os.chdir(project_root)
                
                # Use regular python instead of conda
                cmd = [sys.executable, str(PROJECT_ROOT / 'run_advanced_analysis.py'), '--subject', subject_id]
                
                # Add file-specific parameter if we modify the script
                if file_path != 'all':
                    cmd.extend(['--file', file_path])
                    
                    # Clear previous analysis files for this specific file to avoid confusion
                    file_base = file_path.replace('.edf', '')
                    old_patterns = [
                        f"{subject_id}_{file_base}_seizure_analysis.png",
                        f"{subject_id}_{file_base}_normal_analysis.png", 
                        f"{file_base}_timeline.png"  # WholeFileAnalyzer creates filename_timeline.png
                    ]
                    
                    for pattern in old_patterns:
                        old_file_path = os.path.join(ANALYSIS_FOLDER, pattern)
                        if os.path.exists(old_file_path):
                            os.remove(old_file_path)
                            job.logs.append(f"Removed old analysis file: {pattern}")
                
                job.logs.append(f"Starting analysis for subject {subject_id}")
                job.logs.append(f"File: {file_path}")
                job.logs.append(f"Analysis type: {analysis_type}")
                job.logs.append(f"Working directory: {os.getcwd()}")
                job.logs.append(f"Command: {' '.join(cmd)}")
                
                process = subprocess.Popen(
                    cmd, 
                    stdout=subprocess.PIPE, 
                    stderr=subprocess.STDOUT,  # Combine stderr with stdout
                    text=True,
                    universal_newlines=True,
                    cwd=project_root,
                )
                
                # Monitor progress and capture output
                while True:
                    output = process.stdout.readline()
                    if output == '' and process.poll() is not None:
                        break
                    if output:
                        job.logs.append(output.strip())
                
                # Wait for process to complete
                return_code = process.poll()
                
                # Restore original working directory
                os.chdir(original_cwd)
                
                if return_code == 0:
                    job.status = 'completed'
                    # Get generated analysis files specific to this analysis
                    recent_files = []
                    
                    if file_path != 'all':
                        # For specific file analysis, look for files with the exact file pattern
                        file_base = file_path.replace('.edf', '')
                        expected_patterns = [
                            f"{subject_id}_{file_base}_seizure_analysis.png",
                            f"{subject_id}_{file_base}_normal_analysis.png", 
                            f"{file_base}_timeline.png"
                        ]
                        
                        for pattern in expected_patterns:
                            file_path_check = os.path.join(ANALYSIS_FOLDER, pattern)
                            if os.path.exists(file_path_check):
                                # Check if file was created recently (last 2 minutes)
                                current_time = time.time()
                                if current_time - os.path.getmtime(file_path_check) < 120:  # 2 minutes
                                    recent_files.append(pattern)
                    else:
                        # For 'all files' analysis, get recently created files
                        analysis_files = glob.glob(os.path.join(ANALYSIS_FOLDER, "*.png"))
                        current_time = time.time()
                        for f in analysis_files:
                            if current_time - os.path.getmtime(f) < 300:  # 5 minutes
                                recent_files.append(os.path.basename(f))
                    
                    job.result = {
                        'success': True,
                        'files': recent_files,
                        'subject_id': subject_id,
                        'file_path': file_path
                    }
                    job.logs.append(f"Analysis completed successfully. Generated {len(recent_files)} files.")
                else:
                    job.status = 'failed'
                    job.result = {'success': False, 'error': f'Analysis failed with return code {return_code}'}
                    job.logs.append(f"Analysis failed with return code {return_code}")
                    
            except Exception as e:
                # Restore original working directory on error
                try:
                    os.chdir(original_cwd)
                except:
                    pass
                job.status = 'failed'
                job.result = {'success': False, 'error': str(e)}
                job.logs.append(f"Error during analysis: {str(e)}")
            
            job.end_time = datetime.now()
        
        thread = threading.Thread(target=run_analysis)
        thread.start()
        
        return jsonify({
            'job_id': job_id,
            'status': 'started',
            'message': f'Analysis job started for {subject_id}/{file_path}'
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/results/<filename>', methods=['GET'])
def get_result_file(filename):
    """Download result files."""
    try:
        # Check in analysis results folder
        file_path = os.path.join(ANALYSIS_FOLDER, filename)
        if os.path.exists(file_path):
            return send_file(file_path)
        
        # Check in results folder
        file_path = os.path.join(RESULTS_FOLDER, filename)
        if os.path.exists(file_path):
            return send_file(file_path)
        
        return jsonify({'error': 'File not found'}), 404
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/upload', methods=['POST'])
def upload_file():
    """Upload EEG data files."""
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if file and file.filename.endswith('.edf'):
            filename = secure_filename(file.filename)
            file_path = os.path.join(UPLOAD_FOLDER, filename)
            file.save(file_path)
            
            return jsonify({
                'success': True,
                'filename': filename,
                'message': 'File uploaded successfully'
            })
        else:
            return jsonify({'error': 'Only .edf files are allowed'}), 400
            
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/system/status', methods=['GET'])
def system_status():
    """Get system status with real data."""
    try:
        # Check GPU availability
        gpu_available = torch.cuda.is_available()
        gpu_name = torch.cuda.get_device_name(0) if gpu_available else None
        
        # Check dataset availability
        dataset_available = os.path.exists(DATA_DIR)
        dataset_subjects = 0
        if dataset_available:
            dataset_subjects = sum(
                1 for i in range(1, 25)
                if os.path.exists(os.path.join(DATA_DIR, f"chb{str(i).zfill(2)}"))
            )
        
        # Count models and results
        models_count = len(glob.glob(os.path.join(MODELS_FOLDER, "*.pth"))) if os.path.exists(MODELS_FOLDER) else 0
        results_count = len(glob.glob(os.path.join(ANALYSIS_FOLDER, "*.png"))) if os.path.exists(ANALYSIS_FOLDER) else 0
        
        # Load real performance data
        results_data = load_results_data()
        performance_summary = None
        
        if results_data and results_data.get('patient_specific'):
            ps_data = results_data['patient_specific']
            if ps_data.get('overall_metrics'):
                om = ps_data['overall_metrics']
                performance_summary = {
                    'patients_trained': len(ps_data.get('patient_results', [])),
                    'overall_accuracy': om.get('overall_accuracy', 0),
                    'seizures_detected': om.get('seizures_detected', 0),
                    'total_seizures': om.get('total_seizures', 0),
                    'mean_fdr': om.get('overall_fdr', 0)
                }
        
        return jsonify({
            'gpu': {
                'available': gpu_available,
                'name': gpu_name
            },
            'dataset': {
                'available': dataset_available,
                'path': str(DATA_DIR),
                'subjects': dataset_subjects,
            },
            'models_count': models_count,
            'results_count': results_count,
            'active_jobs': len([j for j in running_jobs.values() if j.status == 'running']),
            'performance_summary': performance_summary
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/results/roc-data', methods=['GET'])
def get_roc_data():
    """Get ROC curve data for dashboard visualization."""
    try:
        results_data = load_results_data()
        if not results_data:
            return jsonify({'error': 'No results data available'}), 404
        
        # Calculate ROC data for patient-specific models
        patient_specific_roc = None
        generalized_roc = None
        
        if results_data.get('patient_specific') and results_data['patient_specific'].get('patient_results'):
            patient_results = results_data['patient_specific']['patient_results']
            overall_metrics = results_data['patient_specific'].get('overall_metrics', {})
            
            # Use overall metrics if available
            if 'overall_sensitivity' in overall_metrics and 'overall_specificity' in overall_metrics:
                sensitivity = overall_metrics['overall_sensitivity'] / 100
                specificity = overall_metrics['overall_specificity'] / 100
            else:
                # Calculate weighted average based on individual patient results
                total_weighted_sens = 0
                total_weighted_spec = 0
                total_seizures = 0
                
                for patient in patient_results:
                    if 'sensitivity' in patient and 'specificity' in patient and 'total_seizures' in patient:
                        weight = patient['total_seizures']
                        total_weighted_sens += (patient['sensitivity'] / 100) * weight
                        total_weighted_spec += (patient['specificity'] / 100) * weight
                        total_seizures += weight
                
                if total_seizures > 0:
                    sensitivity = total_weighted_sens / total_seizures
                    specificity = total_weighted_spec / total_seizures
                else:
                    sensitivity = specificity = 0
            
            if sensitivity > 0 or specificity > 0:
                fpr = 1 - specificity
                
                # Generate ROC curve points
                roc_points = [
                    {'fpr': 0.0, 'tpr': 0.0},
                    {'fpr': fpr, 'tpr': sensitivity},
                    {'fpr': 1.0, 'tpr': 1.0}
                ]
                
                # Calculate AUC using trapezoidal rule
                # AUC = area under ROC curve
                auc = (sensitivity + specificity) / 2  # Simplified approximation
                
                # Calculate individual patient AUCs for comparison
                individual_aucs = []
                for patient in patient_results:
                    if 'sensitivity' in patient and 'specificity' in patient:
                        p_sens = patient['sensitivity'] / 100
                        p_spec = patient['specificity'] / 100
                        p_auc = (p_sens + p_spec) / 2
                        individual_aucs.append(p_auc)
                
                patient_specific_roc = {
                    'points': roc_points,
                    'auc': round(auc, 3),
                    'sensitivity': round(sensitivity, 3),
                    'specificity': round(specificity, 3),
                    'individual_aucs': [round(auc, 3) for auc in individual_aucs],
                    'avg_individual_auc': round(sum(individual_aucs) / len(individual_aucs), 3) if individual_aucs else 0
                }
        
        # Calculate ROC data for generalized model if available
        if results_data.get('generalized'):
            gen_data = results_data['generalized']
            if 'sensitivity' in gen_data and 'specificity' in gen_data:
                sensitivity = gen_data['sensitivity'] / 100
                specificity = gen_data['specificity'] / 100
                fpr = 1 - specificity
                
                roc_points = [
                    {'fpr': 0.0, 'tpr': 0.0},
                    {'fpr': fpr, 'tpr': sensitivity},
                    {'fpr': 1.0, 'tpr': 1.0}
                ]
                
                auc = (sensitivity + specificity) / 2
                
                generalized_roc = {
                    'points': roc_points,
                    'auc': round(auc, 3),
                    'sensitivity': round(sensitivity, 3),
                    'specificity': round(specificity, 3)
                }
        
        return jsonify({
            'patient_specific': patient_specific_roc,
            'generalized': generalized_roc
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000) 