# Model Drift Remediation Agent System

A complete, production-ready, multi-agent system for automated ML model drift detection and remediation.

## 🎯 Overview

This system automatically:
- ✅ Monitors deployed ML models
- ✅ Detects drift (data drift + performance drift)
- ✅ Triggers automatic retraining
- ✅ Redeploys updated models
- ✅ Reports all actions with comprehensive logging

## 📁 Project Structure

```
ModelDriftAgentSystem/
│
├── data/
│   ├── raw/              # Raw data storage
│   ├── processed/        # Processed data storage
│
├── model/
│   ├── model.pkl         # Production model
│   ├── model_v*.pkl      # Versioned models
│
├── agents/
│   ├── monitoring_agent.py        # Performance monitoring
│   ├── drift_detection_agent.py   # Drift detection (KS test + performance)
│   ├── retraining_agent.py        # Automated retraining
│   ├── deployment_agent.py        # Model deployment & versioning
│   ├── reporter_agent.py          # Reporting & alerting
│
├── pipeline/
│   ├── preprocess.py     # Data preprocessing
│   ├── train.py          # Model training
│   ├── evaluate.py       # Model evaluation
│
├── utils/
│   ├── logger.py         # Centralized logging
│   ├── load_data.py      # Data loading utilities
│   ├── config_loader.py  # Configuration management
│
├── config/
│   ├── config.yaml       # System configuration
│
├── logs/
│   ├── app.log          # Application logs
│   ├── *.png            # Performance plots
│   ├── *.txt            # Generated reports
│
├── main.py              # Main orchestrator
├── requirements.txt     # Python dependencies
└── README.md           # This file
```

## 🚀 Quick Start

### Installation

```bash
# Install dependencies
pip install -r requirements.txt

# Or use uv (already configured in Replit)
uv sync
```

### Run the System

```bash
cd ModelDriftAgentSystem
python main.py
```

## 🔧 Configuration

Edit `config/config.yaml` to customize:

- **Model settings**: Path, versioning, algorithm
- **Drift detection**: Thresholds, window size, statistical tests
- **Data**: Dataset selection, train-test split
- **Logging**: Log level, file paths
- **Reporting**: Enable/disable plots, output paths

## 🧠 Multi-Agent Architecture

### 1. Monitoring Agent
- Loads and monitors deployed model
- Computes performance metrics on new data
- Tracks rolling accuracy over time
- Detects performance degradation

### 2. Drift Detection Agent
- **Data Drift**: Uses Kolmogorov-Smirnov test to detect distribution shifts
- **Performance Drift**: Detects accuracy degradation vs baseline
- Comprehensive drift reporting

### 3. Retraining Agent
- Executes complete retraining pipeline
- Manages model versioning (v1, v2, v3...)
- Compares new vs old model performance

### 4. Deployment Agent
- Deploys new model versions to production
- Creates automatic backups
- Supports rollback to previous versions
- Verifies deployment integrity

### 5. Reporter Agent
- Generates comprehensive reports
- Creates performance visualizations
- Provides real-time alerts
- Logs all system events

## 📊 System Lifecycle

The system simulates a complete MLOps lifecycle:

1. **Phase 1**: Train baseline model on clean data
2. **Phase 2**: Monitor performance with normal data
3. **Phase 3**: Introduce synthetic drift (simulation)
4. **Phase 4**: Detect drift using statistical tests
5. **Phase 5**: Automatically retrain model
6. **Phase 6**: Deploy new model with versioning
7. **Phase 7**: Verify drift remediation
8. **Phase 8**: Generate final reports and plots

## 📈 Features

### Statistical Drift Detection
- Kolmogorov-Smirnov test for distribution changes
- Population Stability Index (PSI) calculation
- Performance-based drift detection
- Configurable thresholds

### Model Versioning
- Automatic version incrementing
- Version history tracking
- Easy rollback capability
- Backup management

### Comprehensive Logging
- File-based logging with timestamps
- Separate logs for each phase
- Event tracking
- Error handling with stack traces

### Reporting & Visualization
- Detailed text reports
- Performance history plots
- Drift detection summaries
- Event timelines

## 🛠️ Technology Stack

- **Python**: 3.11+
- **ML**: scikit-learn, NumPy, pandas
- **Visualization**: matplotlib
- **Configuration**: PyYAML
- **Model Persistence**: joblib

## 📝 Example Output

```
================================================================================
MODEL DRIFT REMEDIATION AGENT SYSTEM - STARTING
================================================================================

PHASE 1: INITIAL MODEL TRAINING
✅ Baseline model trained - Accuracy: 0.8889

PHASE 2: MONITORING WITH NORMAL DATA
✅ Normal monitoring complete - Accuracy: 0.9333

PHASE 3: INTRODUCING SYNTHETIC DRIFT
⚠️  Drift introduced for simulation

PHASE 4: DRIFT DETECTION
⚠️  DRIFT DETECTED - Accuracy dropped from 0.8889 to 0.5250

PHASE 5: MODEL RETRAINING
✅ Model retrained - Version: 2, Accuracy: 0.8889

PHASE 6: MODEL DEPLOYMENT
✅ New model deployed and verified

PHASE 7: VERIFICATION
✅ Verification complete - New accuracy: 0.9750

PHASE 8: FINAL REPORTING
✅ Reports and plots generated

✅ SYSTEM LIFECYCLE COMPLETED SUCCESSFULLY
================================================================================
```

## 📦 Dependencies

See `requirements.txt` for full list:
- numpy
- pandas
- scikit-learn
- matplotlib
- pyyaml
- joblib

## 🔐 Design Principles

- **Modular**: Each agent is independent and reusable
- **Config-driven**: All settings in YAML configuration
- **Production-ready**: Error handling, logging, versioning
- **Observable**: Comprehensive logging and reporting
- **Reproducible**: Deterministic with random seeds
- **Free & Local**: No cloud dependencies or paid services

## 🎓 Use Cases

- **ML Model Monitoring**: Production model health tracking
- **Automated MLOps**: Drift detection and remediation
- **Model Lifecycle Management**: Training, deployment, versioning
- **Educational**: Learn MLOps best practices
- **Research**: Experiment with drift detection methods

## 📄 License

Free to use for educational and commercial purposes.

## 🤝 Contributing

This is a demonstration project showcasing MLOps best practices. Feel free to extend and customize for your needs.

---

**Built with ❤️ as a complete MLOps solution**
