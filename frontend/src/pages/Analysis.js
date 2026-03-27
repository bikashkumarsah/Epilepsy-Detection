import React, { useState, useEffect } from 'react';
import { motion } from 'framer-motion';
import { Eye, Download, Image, AlertCircle, CheckCircle, Clock, FileText, Info, Database } from 'lucide-react';
import toast from 'react-hot-toast';
import { ChartBarIcon, PlayIcon, StopIcon, DocumentIcon, EyeIcon } from '@heroicons/react/24/outline';

const Analysis = () => {
  const [subjects, setSubjects] = useState([]);
  const [selectedSubject, setSelectedSubject] = useState('');
  const [selectedFile, setSelectedFile] = useState('');
  const [analysisType, setAnalysisType] = useState('both');
  const [models, setModels] = useState([]);
  const [loading, setLoading] = useState(false);
  const [analysisJob, setAnalysisJob] = useState(null);
  const [jobStatus, setJobStatus] = useState(null);
  const [logs, setLogs] = useState([]);
  const [results, setResults] = useState([]);

  useEffect(() => {
    fetchSubjects();
    fetchModels();
  }, []);

  // Poll job status when analysis is running
  useEffect(() => {
    let interval;
    if (analysisJob && jobStatus?.status === 'running') {
      interval = setInterval(() => {
        fetchJobStatus(analysisJob);
      }, 1000);
    }
    return () => {
      if (interval) clearInterval(interval);
    };
  }, [analysisJob, jobStatus?.status]);

  const fetchSubjects = async () => {
    try {
      const response = await fetch('/api/subjects');
      const data = await response.json();
      setSubjects(data.subjects || []);
    } catch (error) {
      console.error('Error fetching subjects:', error);
      toast.error('Failed to load subjects');
    }
  };

  const fetchModels = async () => {
    try {
      const response = await fetch('/api/models');
      const data = await response.json();
      setModels(data.models || []);
    } catch (error) {
      console.error('Error fetching models:', error);
    }
  };

  const fetchJobStatus = async (jobId) => {
    try {
      const response = await fetch(`/api/jobs/${jobId}`);
      const data = await response.json();
      setJobStatus(data);
      setLogs(data.logs || []);
      
      if (data.status === 'completed' && data.result?.success) {
        setResults(data.result.files || []);
        setAnalysisJob(null);
        toast.success('Analysis completed successfully!');
      } else if (data.status === 'failed') {
        setAnalysisJob(null);
        toast.error('Analysis failed. Please check the logs.');
      }
    } catch (error) {
      console.error('Error fetching job status:', error);
    }
  };

  const startAnalysis = async () => {
    if (!selectedSubject || !selectedFile) {
      toast.error('Please select both a subject and a file');
      return;
    }

    setLoading(true);
    setResults([]);  // Clear previous results immediately
    setLogs([]);
    setJobStatus(null);

    try {
      console.log(`Starting analysis for ${selectedSubject}/${selectedFile}`);
      
      const response = await fetch('/api/analyze', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          subject_id: selectedSubject,
          file_path: selectedFile,
          analysis_type: analysisType,
        }),
      });

      const data = await response.json();
      
      if (data.job_id) {
        setAnalysisJob(data.job_id);
        setJobStatus({ 
          status: 'running', 
          progress: 0,
          subject_id: selectedSubject,
          file_path: selectedFile 
        });
        toast.success('Analysis started successfully!');
        console.log(`Analysis job started: ${data.job_id} for ${selectedSubject}/${selectedFile}`);
      } else {
        toast.error(data.error || 'Failed to start analysis');
      }
    } catch (error) {
      console.error('Error starting analysis:', error);
      toast.error('Failed to start analysis');
    } finally {
      setLoading(false);
    }
  };

  const stopAnalysis = () => {
    setAnalysisJob(null);
    setJobStatus(null);
    setLoading(false);
    toast.info('Analysis stopped');
  };

  const downloadResult = (filename) => {
    const url = `/api/results/${filename}`;
    window.open(url, '_blank');
  };

  const getSelectedSubjectFiles = () => {
    const subject = subjects.find(s => s.id === selectedSubject);
    return subject?.files || [];
  };

  const getFileInfo = (filename) => {
    const files = getSelectedSubjectFiles();
    return files.find(f => f.filename === filename);
  };

  const formatFileSize = (bytes) => {
    if (bytes === 0) return '0 B';
    const k = 1024;
    const sizes = ['B', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return parseFloat((bytes / Math.pow(k, i)).toFixed(1)) + ' ' + sizes[i];
  };

  const getAnalysisTypeDescription = () => {
    switch (analysisType) {
      case 'both':
        return 'Generates both window-level interpretability maps and full timeline visualization';
      case 'window':
        return 'Creates detailed interpretability maps for seizure and normal windows';
      case 'timeline':
        return 'Produces a comprehensive timeline view of the entire EEG recording';
      default:
        return '';
    }
  };

  return (
    <div className="min-h-screen bg-gray-50 py-8">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        {/* Header */}
        <motion.div 
          initial={{ opacity: 0, y: -20 }}
          animate={{ opacity: 1, y: 0 }}
          className="mb-8"
        >
          <h1 className="text-3xl font-bold text-gray-900 flex items-center">
            <ChartBarIcon className="h-8 w-8 mr-3 text-blue-600" />
            EEG Seizure Analysis
          </h1>
          <p className="mt-2 text-lg text-gray-600">
            Generate interpretability visualizations for EEG recordings using AI-powered seizure detection models
          </p>
        </motion.div>

        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          {/* Configuration Panel */}
          <motion.div 
            initial={{ opacity: 0, x: -20 }}
            animate={{ opacity: 1, x: 0 }}
            className="lg:col-span-1"
          >
            <div className="bg-white rounded-lg shadow-lg p-6">
              <h2 className="text-xl font-semibold text-gray-900 mb-6 flex items-center">
                <FileText className="h-5 w-5 mr-2 text-blue-600" />
                Analysis Setup
              </h2>
              
              {/* Step 1: Subject Selection */}
              <div className="mb-6">
                <label className="flex items-center text-sm font-medium text-gray-700 mb-3">
                  <span className="bg-blue-600 text-white text-xs rounded-full w-5 h-5 flex items-center justify-center mr-2">1</span>
                  Select Patient Subject
                </label>
                <select
                  value={selectedSubject}
                  onChange={(e) => {
                    setSelectedSubject(e.target.value);
                    setSelectedFile(''); // Reset file selection when subject changes
                    setResults([]); // Clear previous results
                  }}
                  className="w-full px-4 py-3 border border-gray-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-transparent bg-white transition-colors"
                  disabled={loading}
                >
                  <option value="">Choose a patient...</option>
                  {subjects.map((subject) => (
                    <option key={subject.id} value={subject.id}>
                      {subject.name} ({subject.files_count} EEG files)
                    </option>
                  ))}
                </select>
              </div>

              {/* Step 2: File Selection */}
              {selectedSubject && (
                <motion.div 
                  initial={{ opacity: 0, height: 0 }}
                  animate={{ opacity: 1, height: 'auto' }}
                  className="mb-6"
                >
                  <label className="flex items-center text-sm font-medium text-gray-700 mb-3">
                    <span className="bg-blue-600 text-white text-xs rounded-full w-5 h-5 flex items-center justify-center mr-2">2</span>
                    Select EEG Recording
                  </label>
                  <select
                    value={selectedFile}
                    onChange={(e) => {
                      setSelectedFile(e.target.value);
                      setResults([]); // Clear previous results
                    }}
                    className="w-full px-4 py-3 border border-gray-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-transparent bg-white transition-colors"
                    disabled={loading}
                  >
                    <option value="">Choose an EEG file...</option>
                    <option value="all">🔄 Analyze All Files (Batch Mode)</option>
                    {getSelectedSubjectFiles().map((file) => (
                      <option key={file.filename} value={file.filename}>
                        📊 {file.filename}
                        {file.has_seizures ? ' ⚠️ Contains Seizures' : ' ✅ Normal'}
                      </option>
                    ))}
                  </select>
                  
                  {/* File Info Card */}
                  {selectedFile && selectedFile !== 'all' && (
                    <motion.div 
                      initial={{ opacity: 0 }}
                      animate={{ opacity: 1 }}
                      className="mt-3 p-4 bg-gradient-to-r from-blue-50 to-indigo-50 rounded-lg border border-blue-200"
                    >
                      {(() => {
                        const fileInfo = getFileInfo(selectedFile);
                        return fileInfo ? (
                          <div className="space-y-2">
                            <div className="flex items-center justify-between">
                              <span className="text-blue-700 font-medium">File Size:</span>
                              <span className="text-blue-900 font-semibold">{formatFileSize(fileInfo.size)}</span>
                            </div>
                            <div className="flex items-center justify-between">
                              <span className="text-blue-700 font-medium">Contains Seizures:</span>
                              <span className={`font-semibold flex items-center ${fileInfo.has_seizures ? 'text-red-600' : 'text-green-600'}`}>
                                {fileInfo.has_seizures ? (
                                  <>
                                    <AlertCircle className="h-4 w-4 mr-1" />
                                    Yes
                                  </>
                                ) : (
                                  <>
                                    <CheckCircle className="h-4 w-4 mr-1" />
                                    No
                                  </>
                                )}
                              </span>
                            </div>
                          </div>
                        ) : null;
                      })()}
                    </motion.div>
                  )}
                </motion.div>
              )}

              {/* Step 3: Analysis Type */}
              {selectedFile && (
                <motion.div 
                  initial={{ opacity: 0, height: 0 }}
                  animate={{ opacity: 1, height: 'auto' }}
                  className="mb-6"
                >
                  <label className="flex items-center text-sm font-medium text-gray-700 mb-3">
                    <span className="bg-blue-600 text-white text-xs rounded-full w-5 h-5 flex items-center justify-center mr-2">3</span>
                    Choose Analysis Type
                  </label>
                  <select
                    value={analysisType}
                    onChange={(e) => setAnalysisType(e.target.value)}
                    className="w-full px-4 py-3 border border-gray-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-transparent bg-white transition-colors"
                    disabled={loading}
                  >
                    <option value="both">🎯 Complete Analysis (Recommended)</option>
                    <option value="window">🔍 Window Analysis Only</option>
                    <option value="timeline">📈 Timeline Analysis Only</option>
                  </select>
                  
                  {/* Analysis Type Info */}
                  <div className="mt-3 p-3 bg-gray-50 rounded-lg border">
                    <div className="flex items-start">
                      <Info className="h-4 w-4 text-blue-600 mt-0.5 mr-2 flex-shrink-0" />
                      <p className="text-sm text-gray-600">{getAnalysisTypeDescription()}</p>
                    </div>
                  </div>
                </motion.div>
              )}

              {/* Step 4: Run Analysis */}
              <div className="space-y-4">
                {!analysisJob ? (
                  <motion.button
                    whileHover={{ scale: 1.02 }}
                    whileTap={{ scale: 0.98 }}
                    onClick={startAnalysis}
                    disabled={loading || !selectedSubject || !selectedFile}
                    className="w-full bg-gradient-to-r from-blue-600 to-indigo-600 text-white px-6 py-4 rounded-lg hover:from-blue-700 hover:to-indigo-700 disabled:from-gray-400 disabled:to-gray-400 disabled:cursor-not-allowed flex items-center justify-center text-lg font-semibold shadow-lg transition-all duration-200"
                  >
                    <PlayIcon className="h-6 w-6 mr-3" />
                    {loading ? (
                      <>
                        <div className="animate-spin rounded-full h-5 w-5 border-b-2 border-white mr-2"></div>
                        Starting Analysis...
                      </>
                    ) : 'Start Analysis'}
                  </motion.button>
                ) : (
                  <motion.button
                    whileHover={{ scale: 1.02 }}
                    whileTap={{ scale: 0.98 }}
                    onClick={stopAnalysis}
                    className="w-full bg-gradient-to-r from-red-600 to-red-700 text-white px-6 py-4 rounded-lg hover:from-red-700 hover:to-red-800 flex items-center justify-center text-lg font-semibold shadow-lg transition-all duration-200"
                  >
                    <StopIcon className="h-6 w-6 mr-3" />
                    Stop Analysis
                  </motion.button>
                )}
              </div>

              {/* Model Info Card */}
              <div className="mt-8 pt-6 border-t border-gray-200">
                <h3 className="text-sm font-medium text-gray-700 mb-3 flex items-center">
                  <Database className="h-4 w-4 mr-2" />
                  Available AI Models
                </h3>
                <div className="grid grid-cols-2 gap-3 text-sm">
                  <div className="bg-blue-50 p-3 rounded-lg text-center">
                    <div className="font-semibold text-blue-800">{models.filter(m => m.type === 'patient_specific').length}</div>
                    <div className="text-blue-600">Patient-Specific</div>
                  </div>
                  <div className="bg-green-50 p-3 rounded-lg text-center">
                    <div className="font-semibold text-green-800">{models.filter(m => m.type === 'generalized').length}</div>
                    <div className="text-green-600">Generalized</div>
                  </div>
                </div>
              </div>
            </div>
          </motion.div>

          {/* Results Panel */}
          <motion.div 
            initial={{ opacity: 0, x: 20 }}
            animate={{ opacity: 1, x: 0 }}
            className="lg:col-span-2"
          >
            {/* Job Status */}
            {jobStatus && (
              <motion.div 
                initial={{ opacity: 0, y: 20 }}
                animate={{ opacity: 1, y: 0 }}
                className="bg-white rounded-lg shadow-lg p-6 mb-6"
              >
                <h2 className="text-xl font-semibold text-gray-900 mb-4 flex items-center">
                  <Clock className="h-5 w-5 mr-2 text-blue-600" />
                  Analysis Progress
                </h2>
                
                {/* Current Analysis Info */}
                <div className="mb-6 p-4 bg-gradient-to-r from-blue-50 to-indigo-50 rounded-lg border border-blue-200">
                  <div className="grid grid-cols-1 md:grid-cols-3 gap-4 text-sm">
                    <div>
                      <span className="text-blue-700 font-medium">Patient:</span>
                      <div className="text-blue-900 font-semibold">{jobStatus.subject_id || selectedSubject}</div>
                    </div>
                    <div>
                      <span className="text-blue-700 font-medium">File:</span>
                      <div className="text-blue-900 font-semibold truncate">{jobStatus.file_path || selectedFile}</div>
                    </div>
                    <div>
                      <span className="text-blue-700 font-medium">Type:</span>
                      <div className="text-blue-900 font-semibold">{analysisType === 'both' ? 'Complete' : analysisType === 'window' ? 'Window' : 'Timeline'}</div>
                    </div>
                  </div>
                </div>
                
                {/* Status and Progress */}
                <div className="mb-6">
                  <div className="flex justify-between items-center mb-3">
                    <span className="text-sm font-medium text-gray-700">Analysis Status</span>
                    <div className={`flex items-center px-3 py-1 rounded-full text-sm font-medium ${
                      jobStatus.status === 'completed' ? 'bg-green-100 text-green-800' :
                      jobStatus.status === 'failed' ? 'bg-red-100 text-red-800' :
                      'bg-blue-100 text-blue-800'
                    }`}>
                      {jobStatus.status === 'completed' && <CheckCircle className="h-4 w-4 mr-1" />}
                      {jobStatus.status === 'failed' && <AlertCircle className="h-4 w-4 mr-1" />}
                      {jobStatus.status === 'running' && <div className="animate-spin rounded-full h-4 w-4 border-b-2 border-blue-600 mr-1"></div>}
                      {jobStatus.status.charAt(0).toUpperCase() + jobStatus.status.slice(1)}
                    </div>
                  </div>
                  
                  {/* Progress Bar */}
                  <div className="w-full bg-gray-200 rounded-full h-3 overflow-hidden">
                    <motion.div 
                      initial={{ width: 0 }}
                      animate={{ 
                        width: `${jobStatus.status === 'completed' ? 100 : jobStatus.progress || 15}%` 
                      }}
                      transition={{ duration: 0.5 }}
                      className={`h-3 transition-all duration-500 ${
                        jobStatus.status === 'completed' ? 'bg-gradient-to-r from-green-500 to-green-600' :
                        jobStatus.status === 'failed' ? 'bg-gradient-to-r from-red-500 to-red-600' :
                        'bg-gradient-to-r from-blue-500 to-indigo-600'
                      }`}
                    />
                  </div>
                  
                  {/* Progress Text */}
                  <div className="text-right mt-2">
                    <span className="text-sm text-gray-600">
                      {jobStatus.status === 'completed' ? '100%' : 
                       jobStatus.status === 'failed' ? 'Failed' :
                       `${jobStatus.progress || 15}%`}
                    </span>
                  </div>
                </div>

                {/* Console Output */}
                {logs.length > 0 && (
                  <div>
                    <h3 className="text-sm font-medium text-gray-700 mb-3 flex items-center">
                      <FileText className="h-4 w-4 mr-2" />
                      Real-time Console Output
                    </h3>
                    <div className="bg-gray-900 text-green-400 p-4 rounded-lg font-mono text-sm max-h-64 overflow-y-auto border">
                      {logs.map((log, index) => (
                        <motion.div 
                          key={index}
                          initial={{ opacity: 0 }}
                          animate={{ opacity: 1 }}
                          className="mb-1"
                        >
                          {log}
                        </motion.div>
                      ))}
                      {jobStatus.status === 'running' && (
                        <div className="flex items-center mt-2">
                          <div className="animate-pulse bg-green-400 rounded-full w-2 h-2 mr-2"></div>
                          <span className="text-green-300">Processing...</span>
                        </div>
                      )}
                    </div>
                  </div>
                )}
              </motion.div>
            )}

            {/* Results Display */}
            {results.length > 0 && (
              <motion.div 
                initial={{ opacity: 0, y: 20 }}
                animate={{ opacity: 1, y: 0 }}
                className="bg-white rounded-lg shadow-lg p-6"
              >
                <h2 className="text-xl font-semibold text-gray-900 mb-6 flex items-center">
                  <CheckCircle className="h-5 w-5 mr-2 text-green-600" />
                  Analysis Results Ready
                </h2>
                
                {/* Success Message */}
                <div className="mb-6 p-4 bg-green-50 border border-green-200 rounded-lg">
                  <div className="flex items-center">
                    <CheckCircle className="h-5 w-5 text-green-600 mr-2" />
                    <span className="text-green-800 font-medium">
                      Analysis completed successfully! Generated {results.length} visualization{results.length > 1 ? 's' : ''}.
                    </span>
                  </div>
                </div>
                
                {/* Results Grid */}
                <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
                  {results.map((filename, index) => {
                    const isTimeline = filename.includes('timeline');
                    const isSeizure = filename.includes('seizure');
                    const isNormal = filename.includes('normal');
                    
                    return (
                      <motion.div 
                        key={index}
                        initial={{ opacity: 0, scale: 0.9 }}
                        animate={{ opacity: 1, scale: 1 }}
                        transition={{ delay: index * 0.1 }}
                        className="border border-gray-200 rounded-lg p-4 hover:shadow-lg transition-shadow duration-200"
                      >
                        <div className="flex items-center justify-between mb-3">
                          <div className="flex items-center">
                            {isTimeline && <Image className="h-5 w-5 text-blue-600 mr-2" />}
                            {isSeizure && <AlertCircle className="h-5 w-5 text-red-600 mr-2" />}
                            {isNormal && <CheckCircle className="h-5 w-5 text-green-600 mr-2" />}
                            <span className={`text-xs px-2 py-1 rounded-full font-medium ${
                              isTimeline ? 'bg-blue-100 text-blue-800' :
                              isSeizure ? 'bg-red-100 text-red-800' :
                              'bg-green-100 text-green-800'
                            }`}>
                              {isTimeline ? 'Timeline' : isSeizure ? 'Seizure' : 'Normal'}
                            </span>
                          </div>
                          <DocumentIcon className="h-5 w-5 text-gray-400" />
                        </div>
                        
                        <h3 className="font-medium text-gray-900 text-sm mb-3 line-clamp-2" title={filename}>
                          {filename.replace(/^chb\d+_/, '').replace(/\.(png|jpg|jpeg)$/, '')}
                        </h3>
                        
                        <button
                          onClick={() => downloadResult(filename)}
                          className="w-full bg-gradient-to-r from-blue-500 to-indigo-600 text-white px-4 py-2 rounded-lg text-sm hover:from-blue-600 hover:to-indigo-700 flex items-center justify-center transition-all duration-200 shadow-md hover:shadow-lg"
                        >
                          <EyeIcon className="h-4 w-4 mr-2" />
                          View Visualization
                        </button>
                      </motion.div>
                    );
                  })}
                </div>
                
                {/* Download All Button */}
                {results.length > 1 && (
                  <div className="mt-6 pt-6 border-t border-gray-200">
                    <button className="w-full bg-gradient-to-r from-green-600 to-emerald-600 text-white px-6 py-3 rounded-lg hover:from-green-700 hover:to-emerald-700 flex items-center justify-center text-lg font-semibold shadow-lg transition-all duration-200">
                      <Download className="h-5 w-5 mr-2" />
                      Download All Results
                    </button>
                  </div>
                )}
              </motion.div>
            )}

            {/* Welcome/Instructions */}
            {!analysisJob && results.length === 0 && (
              <motion.div 
                initial={{ opacity: 0, y: 20 }}
                animate={{ opacity: 1, y: 0 }}
                className="bg-white rounded-lg shadow-lg p-8"
              >
                <div className="text-center mb-8">
                  <div className="mx-auto w-24 h-24 bg-gradient-to-br from-blue-500 to-indigo-600 rounded-full flex items-center justify-center mb-4">
                    <ChartBarIcon className="h-12 w-12 text-white" />
                  </div>
                  <h2 className="text-2xl font-bold text-gray-900 mb-2">Welcome to EEG Analysis</h2>
                  <p className="text-gray-600 max-w-md mx-auto">
                    Generate AI-powered interpretability visualizations for EEG seizure detection
                  </p>
                </div>

                {/* How to Use Guide */}
                <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                  <div>
                    <h3 className="text-lg font-semibold text-gray-900 mb-4 flex items-center">
                      <Info className="h-5 w-5 mr-2 text-blue-600" />
                      How to Get Started
                    </h3>
                    <div className="space-y-3">
                      <div className="flex items-start">
                        <span className="bg-blue-600 text-white text-xs rounded-full w-6 h-6 flex items-center justify-center mr-3 mt-0.5 flex-shrink-0">1</span>
                        <span className="text-sm text-gray-700">Select a patient subject from the CHB-MIT database</span>
                      </div>
                      <div className="flex items-start">
                        <span className="bg-blue-600 text-white text-xs rounded-full w-6 h-6 flex items-center justify-center mr-3 mt-0.5 flex-shrink-0">2</span>
                        <span className="text-sm text-gray-700">Choose a specific EEG recording or analyze all files</span>
                      </div>
                      <div className="flex items-start">
                        <span className="bg-blue-600 text-white text-xs rounded-full w-6 h-6 flex items-center justify-center mr-3 mt-0.5 flex-shrink-0">3</span>
                        <span className="text-sm text-gray-700">Select your preferred analysis type</span>
                      </div>
                      <div className="flex items-start">
                        <span className="bg-blue-600 text-white text-xs rounded-full w-6 h-6 flex items-center justify-center mr-3 mt-0.5 flex-shrink-0">4</span>
                        <span className="text-sm text-gray-700">Click "Start Analysis" and monitor progress</span>
                      </div>
                    </div>
                  </div>
                  
                  <div>
                    <h3 className="text-lg font-semibold text-gray-900 mb-4 flex items-center">
                      <Eye className="h-5 w-5 mr-2 text-green-600" />
                      What You'll Get
                    </h3>
                    <div className="space-y-3">
                      <div className="flex items-start">
                        <CheckCircle className="h-5 w-5 text-green-600 mr-3 mt-0.5 flex-shrink-0" />
                        <span className="text-sm text-gray-700">Window-level interpretability heatmaps</span>
                      </div>
                      <div className="flex items-start">
                        <CheckCircle className="h-5 w-5 text-green-600 mr-3 mt-0.5 flex-shrink-0" />
                        <span className="text-sm text-gray-700">Full timeline seizure probability plots</span>
                      </div>
                      <div className="flex items-start">
                        <CheckCircle className="h-5 w-5 text-green-600 mr-3 mt-0.5 flex-shrink-0" />
                        <span className="text-sm text-gray-700">Channel-wise feature importance analysis</span>
                      </div>
                      <div className="flex items-start">
                        <CheckCircle className="h-5 w-5 text-green-600 mr-3 mt-0.5 flex-shrink-0" />
                        <span className="text-sm text-gray-700">Interactive visualization downloads</span>
                      </div>
                    </div>
                  </div>
                </div>
                
                {/* Feature Highlights */}
                <div className="mt-8 p-6 bg-gradient-to-r from-blue-50 to-indigo-50 rounded-lg border border-blue-200">
                  <h4 className="font-semibold text-blue-900 mb-3 flex items-center">
                    <AlertCircle className="h-5 w-5 mr-2" />
                    Key Features
                  </h4>
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-sm text-blue-800">
                    <div className="flex items-center">
                      <div className="w-2 h-2 bg-blue-600 rounded-full mr-2"></div>
                      Automatic model selection per patient
                    </div>
                    <div className="flex items-center">
                      <div className="w-2 h-2 bg-blue-600 rounded-full mr-2"></div>
                      Real-time progress monitoring
                    </div>
                    <div className="flex items-center">
                      <div className="w-2 h-2 bg-blue-600 rounded-full mr-2"></div>
                      Seizure vs normal window analysis
                    </div>
                    <div className="flex items-center">
                      <div className="w-2 h-2 bg-blue-600 rounded-full mr-2"></div>
                      High-resolution visualization exports
                    </div>
                  </div>
                </div>
              </motion.div>
            )}
          </motion.div>
        </div>
      </div>
    </div>
  );
};

export default Analysis; 