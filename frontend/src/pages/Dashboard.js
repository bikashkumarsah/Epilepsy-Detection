import React, { useState, useEffect } from 'react';
import { motion } from 'framer-motion';
import { 
  Cpu, 
  Database, 
  Activity, 
  CheckCircle, 
  XCircle, 
  TrendingUp,
  Target,
  AlertTriangle,
  BarChart3,
  PieChart,
  FileText
} from 'lucide-react';
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
  PieChart as RechartsPieChart,
  Pie,
  Cell
} from 'recharts';
import axios from 'axios';

const Dashboard = () => {
  const [systemStatus, setSystemStatus] = useState(null);
  const [performanceData, setPerformanceData] = useState(null);
  const [rocData, setRocData] = useState(null);
  const [selectedModel, setSelectedModel] = useState('patient_specific');
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    fetchSystemStatus();
    fetchPerformanceData();
    fetchRocData();
  }, []);

  const fetchSystemStatus = async () => {
    try {
      const response = await axios.get('/api/system/status');
      setSystemStatus(response.data);
    } catch (error) {
      console.error('Error fetching system status:', error);
    }
  };

  const fetchPerformanceData = async () => {
    try {
      const response = await axios.get('/api/results/performance');
      setPerformanceData(response.data);
    } catch (error) {
      console.error('Error fetching performance data:', error);
    } finally {
      setLoading(false);
    }
  };

  const fetchRocData = async () => {
    try {
      const response = await axios.get('/api/results/roc-data');
      setRocData(response.data);
    } catch (error) {
      console.error('Error fetching ROC data:', error);
    }
  };

  const StatusCard = ({ title, status, icon: Icon, details }) => (
    <motion.div
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      className="bg-white rounded-lg shadow p-6"
    >
      <div className="flex items-center justify-between">
        <div className="flex items-center space-x-3">
          <div className={`p-2 rounded-lg ${status ? 'bg-green-100' : 'bg-red-100'}`}>
            <Icon className={`h-6 w-6 ${status ? 'text-green-600' : 'text-red-600'}`} />
          </div>
          <div>
            <h3 className="text-lg font-semibold text-gray-800">{title}</h3>
            <p className="text-sm text-gray-600">{details}</p>
          </div>
        </div>
        {status ? (
          <CheckCircle className="h-8 w-8 text-green-500" />
        ) : (
          <XCircle className="h-8 w-8 text-red-500" />
        )}
      </div>
    </motion.div>
  );

  const MetricCard = ({ title, value, unit, icon: Icon, color = 'blue', subtitle = null }) => (
    <motion.div
      initial={{ opacity: 0, scale: 0.9 }}
      animate={{ opacity: 1, scale: 1 }}
      className="bg-white rounded-lg shadow p-6"
    >
      <div className="flex items-center justify-between">
        <div>
          <p className="text-sm font-medium text-gray-600">{title}</p>
          <p className="text-2xl font-bold text-gray-900">
            {value}<span className="text-sm font-normal text-gray-500 ml-1">{unit}</span>
          </p>
          {subtitle && (
            <p className="text-xs text-gray-500 mt-1">{subtitle}</p>
          )}
        </div>
        <div className={`p-3 rounded-full bg-${color}-100`}>
          <Icon className={`h-6 w-6 text-${color}-600`} />
        </div>
      </div>
    </motion.div>
  );

  // Generate confusion matrix data for visualization
  const generateConfusionMatrix = () => {
    if (!performanceData?.patient_specific?.overall_metrics) return [];
    
    const om = performanceData.patient_specific.overall_metrics;
    const totalWindows = 722941; // From the results
    const seizureWindows = 28485;
    const normalWindows = totalWindows - seizureWindows;
    
    const trueSeizure = Math.round(seizureWindows * (om.overall_sensitivity / 100));
    const falseNegative = seizureWindows - trueSeizure;
    const trueNormal = Math.round(normalWindows * (om.overall_specificity / 100));
    const falsePositive = normalWindows - trueNormal;
    
    return [
      { name: 'True Normal', value: trueNormal, color: '#10b981' },
      { name: 'False Positive', value: falsePositive, color: '#f59e0b' },
      { name: 'False Negative', value: falseNegative, color: '#ef4444' },
      { name: 'True Seizure', value: trueSeizure, color: '#3b82f6' }
    ];
  };

  const COLORS = ['#10b981', '#f59e0b', '#ef4444', '#3b82f6'];

  if (loading) {
    return (
      <div className="flex items-center justify-center h-64">
        <div className="animate-spin rounded-full h-12 w-12 border-b-2 border-primary-600"></div>
      </div>
    );
  }

  const patientSpecific = performanceData?.patient_specific;
  const generalized = performanceData?.generalized;
  const overallMetrics = patientSpecific?.overall_metrics;
  const currentData = selectedModel === 'patient_specific' ? patientSpecific : generalized;
  const confusionMatrix = generateConfusionMatrix();

  return (
    <div className="space-y-6">
      <motion.div
        initial={{ opacity: 0, y: -20 }}
        animate={{ opacity: 1, y: 0 }}
        className="text-center"
      >
        <h1 className="text-3xl font-bold text-gray-900 mb-2">
          EEG Epilepsy Detection Dashboard
        </h1>
        <p className="text-lg text-gray-600 max-w-2xl mx-auto">
          Advanced deep learning platform for automated seizure detection using 
          Stacked 1D-CNN architecture with comprehensive performance analytics
        </p>
      </motion.div>

      {/* System Status */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        <StatusCard
          title="GPU Acceleration"
          status={systemStatus?.gpu?.available}
          icon={Cpu}
          details={systemStatus?.gpu?.name || 'No GPU detected'}
        />
        <StatusCard
          title="CHB-MIT Dataset"
          status={systemStatus?.dataset?.available}
          icon={Database}
          details={`${systemStatus?.dataset?.subjects || 0} subjects available`}
        />
      </div>

      {/* Model Selection */}
      <div className="flex justify-center space-x-4">
        <button
          onClick={() => setSelectedModel('patient_specific')}
          className={`px-6 py-3 rounded-lg font-medium transition-colors ${
            selectedModel === 'patient_specific'
              ? 'bg-blue-600 text-white shadow-lg'
              : 'bg-gray-200 text-gray-700 hover:bg-gray-300'
          }`}
        >
          Patient-Specific Models
        </button>
        {generalized && (
          <button
            onClick={() => setSelectedModel('generalized')}
            className={`px-6 py-3 rounded-lg font-medium transition-colors ${
              selectedModel === 'generalized'
                ? 'bg-green-600 text-white shadow-lg'
                : 'bg-gray-200 text-gray-700 hover:bg-gray-300'
            }`}
          >
            Generalized Model
          </button>
        )}
      </div>

      {/* Key Performance Metrics */}
      {currentData && (
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6"
        >
          <MetricCard
            title="Accuracy"
            value={selectedModel === 'patient_specific' ? overallMetrics?.overall_accuracy : generalized?.accuracy}
            unit="%"
            icon={Target}
            color="blue"
            subtitle={selectedModel === 'patient_specific' ? 'Cross-patient average' : 'Cross-patient validation'}
          />
          <MetricCard
            title="Sensitivity"
            value={selectedModel === 'patient_specific' ? overallMetrics?.overall_sensitivity : generalized?.sensitivity}
            unit="%"
            icon={TrendingUp}
            color="green"
            subtitle="Seizure detection rate"
          />
          <MetricCard
            title="Seizures Detected"
            value={selectedModel === 'patient_specific' ? 
              `${overallMetrics?.seizures_detected}/${overallMetrics?.total_seizures}` :
              `${generalized?.seizures_detected}/${generalized?.total_seizures}`}
            unit=""
            icon={Activity}
            color="purple"
            subtitle={selectedModel === 'patient_specific' ? 
              `${((overallMetrics?.seizures_detected / overallMetrics?.total_seizures) * 100).toFixed(1)}% detection rate` :
              `${generalized?.event_sensitivity}% detection rate`}
          />
          <MetricCard
            title="False Detections"
            value={selectedModel === 'patient_specific' ? overallMetrics?.overall_fdr : generalized?.fdr}
            unit="/hour"
            icon={AlertTriangle}
            color="orange"
            subtitle="Clinical threshold"
          />
        </motion.div>
      )}

      {/* ROC Curve and Performance Visualizations */}
      {rocData && (
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          className="grid grid-cols-1 lg:grid-cols-2 gap-6"
        >
          {/* ROC Curve */}
          <div className="bg-white rounded-lg shadow p-6">
            <div className="mb-4">
              <h2 className="text-xl font-semibold text-gray-800 flex items-center">
                <BarChart3 className="h-5 w-5 mr-2 text-blue-600" />
                ROC Curve Analysis
              </h2>
            </div>
            <div className="h-80">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e0e0e0" />
                  <XAxis 
                    type="number"
                    domain={[0, 1]}
                    dataKey="fpr"
                    label={{ value: 'False Positive Rate', position: 'insideBottom', offset: -5 }}
                  />
                  <YAxis 
                    type="number"
                    domain={[0, 1]}
                    label={{ value: 'True Positive Rate', angle: -90, position: 'insideLeft' }}
                  />
                  <Tooltip 
                    labelFormatter={(value) => `FPR: ${value}`}
                    formatter={(value, name) => [value, name === 'tpr' ? 'TPR' : name]}
                  />
                  <Legend />
                  
                  {/* Diagonal line (random classifier) */}
                  <Line
                    data={[{fpr: 0, tpr: 0}, {fpr: 1, tpr: 1}]}
                    type="monotone"
                    dataKey="tpr"
                    stroke="#cccccc"
                    strokeDasharray="5 5"
                    dot={false}
                    name="Random Classifier"
                  />
                  
                  {/* Patient-specific ROC */}
                  {rocData.patient_specific && selectedModel === 'patient_specific' && (
                    <Line
                      data={rocData.patient_specific.points}
                      type="monotone"
                      dataKey="tpr"
                      stroke="#2563eb"
                      strokeWidth={3}
                      dot={{ fill: '#2563eb', strokeWidth: 2, r: 4 }}
                      name={`Patient-Specific (AUC: ${rocData.patient_specific.auc})`}
                    />
                  )}
                  
                  {/* Generalized ROC */}
                  {rocData.generalized && selectedModel === 'generalized' && (
                    <Line
                      data={rocData.generalized.points}
                      type="monotone"
                      dataKey="tpr"
                      stroke="#dc2626"
                      strokeWidth={3}
                      dot={{ fill: '#dc2626', strokeWidth: 2, r: 4 }}
                      name={`Generalized (AUC: ${rocData.generalized.auc})`}
                    />
                  )}
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Classification Distribution */}
          {selectedModel === 'patient_specific' && confusionMatrix.length > 0 && (
            <div className="bg-white rounded-lg shadow p-6">
              <div className="mb-4">
                <h2 className="text-xl font-semibold text-gray-800 flex items-center">
                  <PieChart className="h-5 w-5 mr-2 text-green-600" />
                  Classification Distribution
                </h2>
              </div>
              <div className="h-[32rem]">
                <ResponsiveContainer width="100%" height="100%">
                  <RechartsPieChart>
                    <Pie
                      data={confusionMatrix}
                      cx="50%"
                      cy="50%"
                      labelLine={false}
                      label={({ name, percent }) => `${name} ${(percent * 100).toFixed(1)}%`}
                      outerRadius={140}
                      fill="#8884d8"
                      dataKey="value"
                    >
                      {confusionMatrix.map((entry, index) => (
                        <Cell key={`cell-${index}`} fill={COLORS[index % COLORS.length]} />
                      ))}
                    </Pie>
                    <Tooltip formatter={(value) => [value.toLocaleString(), 'Windows']} />
                  </RechartsPieChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}

          {/* AUC Performance Summary for Generalized */}
          {selectedModel === 'generalized' && rocData.generalized && (
            <div className="bg-white rounded-lg shadow p-6">
              <div className="mb-4">
                <h2 className="text-xl font-semibold text-gray-800 flex items-center">
                  <Target className="h-5 w-5 mr-2 text-green-600" />
                  Cross-Patient Performance
                </h2>
              </div>
              <div className="space-y-4">
                <div className="grid grid-cols-3 gap-4">
                  <div className="text-center p-4 bg-blue-50 rounded-lg">
                    <div className="text-2xl font-bold text-blue-600">{(rocData.generalized.auc * 100).toFixed(1)}%</div>
                    <div className="text-sm text-blue-700">AUC Score</div>
                  </div>
                  <div className="text-center p-4 bg-green-50 rounded-lg">
                    <div className="text-2xl font-bold text-green-600">{(rocData.generalized.sensitivity * 100).toFixed(1)}%</div>
                    <div className="text-sm text-green-700">Sensitivity</div>
                  </div>
                  <div className="text-center p-4 bg-purple-50 rounded-lg">
                    <div className="text-2xl font-bold text-purple-600">{(rocData.generalized.specificity * 100).toFixed(1)}%</div>
                    <div className="text-sm text-purple-700">Specificity</div>
                  </div>
                </div>
                <div className="p-4 bg-gray-50 rounded-lg">
                  <h4 className="font-semibold text-gray-800 mb-2">Cross-Patient Insights</h4>
                  <ul className="text-sm text-gray-600 space-y-1">
                    <li>• Tested on {generalized?.test_subjects?.length || 0} unseen patients</li>
                    <li>• Trained on {generalized?.train_subjects?.length || 0} patient subjects</li>
                    <li>• Demonstrates reasonable generalization capability</li>
                    <li>• Higher false detection rate expected for cross-patient use</li>
                  </ul>
                </div>
              </div>
            </div>
          )}
        </motion.div>
      )}

      {/* Event-Based Detection Performance */}
      {currentData && (
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          className="bg-white rounded-lg shadow p-6"
        >
          <div className="mb-6">
            <h2 className="text-xl font-semibold text-gray-800 flex items-center">
              <Activity className="h-5 w-5 mr-2 text-blue-600" />
              Event-Based Detection Performance
            </h2>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
            <div className="text-center p-6 bg-green-50 rounded-lg border border-green-200">
              <div className="text-3xl font-bold text-green-600 mb-2">
                {selectedModel === 'patient_specific' ? 
                  `${overallMetrics?.seizures_detected}/${overallMetrics?.total_seizures}` :
                  `${generalized?.seizures_detected}/${generalized?.total_seizures}`}
              </div>
              <div className="text-sm text-green-700 font-medium">Seizures Detected</div>
              <div className="text-xs text-green-600 mt-1">
                {selectedModel === 'patient_specific' ? 
                  `${((overallMetrics?.seizures_detected / overallMetrics?.total_seizures) * 100).toFixed(1)}% Detection Rate` :
                  `${generalized?.event_sensitivity}% Detection Rate`}
              </div>
            </div>
            <div className="text-center p-6 bg-blue-50 rounded-lg border border-blue-200">
              <div className="text-3xl font-bold text-blue-600 mb-2">
                {selectedModel === 'patient_specific' ? 
                  `${overallMetrics?.mean_latency}s` :
                  `${generalized?.latency}s`}
              </div>
              <div className="text-sm text-blue-700 font-medium">Mean Detection Latency</div>
              <div className="text-xs text-blue-600 mt-1">Time to seizure detection</div>
            </div>
            <div className="text-center p-6 bg-orange-50 rounded-lg border border-orange-200">
              <div className="text-3xl font-bold text-orange-600 mb-2">
                {selectedModel === 'patient_specific' ? overallMetrics?.overall_fdr : generalized?.fdr}
              </div>
              <div className="text-sm text-orange-700 font-medium">False Detections per Hour</div>
              <div className="text-xs text-orange-600 mt-1">
                {selectedModel === 'patient_specific' ? 'Clinically acceptable' : 'Higher for cross-patient'}
              </div>
            </div>
          </div>
        </motion.div>
      )}

      {/* Performance Summary */}
      <motion.div
        initial={{ opacity: 0, y: 20 }}
        animate={{ opacity: 1, y: 0 }}
        className="bg-white rounded-lg shadow p-6"
      >
        <div className="mb-6">
          <h2 className="text-xl font-semibold text-gray-800 flex items-center">
            <FileText className="h-5 w-5 mr-2 text-blue-600" />
            System Performance Summary
          </h2>
        </div>
        <div className="space-y-4">
          {selectedModel === 'patient_specific' && overallMetrics && (
            <div className="p-4 bg-green-50 border border-green-200 rounded-lg">
              <h4 className="font-semibold text-green-800 mb-2">Excellent Patient-Specific Performance</h4>
              <p className="text-green-700 text-sm">
                Patient-specific models achieve outstanding performance with {overallMetrics.overall_accuracy}% accuracy 
                and {overallMetrics.overall_sensitivity}% sensitivity. Successfully detected {overallMetrics.seizures_detected} 
                out of {overallMetrics.total_seizures} seizures ({((overallMetrics.seizures_detected / overallMetrics.total_seizures) * 100).toFixed(1)}% detection rate) 
                with only {overallMetrics.overall_fdr} false detections per hour.
              </p>
            </div>
          )}
          
          {selectedModel === 'generalized' && generalized && (
            <div className="p-4 bg-blue-50 border border-blue-200 rounded-lg">
              <h4 className="font-semibold text-blue-800 mb-2">Cross-Patient Generalization</h4>
              <p className="text-blue-700 text-sm">
                The generalized model trained on {generalized.train_subjects?.length || 0} subjects achieves {generalized.accuracy}% accuracy 
                when tested on {generalized.test_subjects?.length || 0} unseen patients. Demonstrates reasonable cross-patient generalization 
                with {generalized.event_sensitivity}% seizure detection rate and {generalized.fdr} false detections per hour.
              </p>
            </div>
          )}
          
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4 text-sm text-gray-600">
            <div className="p-3 bg-gray-50 rounded-lg">
              <div className="font-semibold text-gray-800 mb-1">Architecture</div>
              <div>Stacked 1D-CNN (Wang et al. 2021)</div>
            </div>
            <div className="p-3 bg-gray-50 rounded-lg">
              <div className="font-semibold text-gray-800 mb-1">Dataset</div>
              <div>CHB-MIT Scalp EEG Database</div>
            </div>
            <div className="p-3 bg-gray-50 rounded-lg">
              <div className="font-semibold text-gray-800 mb-1">Patients Analyzed</div>
              <div>{patientSpecific?.patient_results?.length || 0} subjects</div>
            </div>
          </div>
        </div>
      </motion.div>
    </div>
  );
};

export default Dashboard; 