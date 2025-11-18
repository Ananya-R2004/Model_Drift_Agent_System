# Model Drift Remediation Agent System

## Overview

An automated ML operations system that monitors deployed machine learning models for performance degradation and data distribution changes. When drift is detected, the system automatically retrains models using fresh data, redeploys the improved version, and generates comprehensive reports of all actions taken. Built entirely in Python using scikit-learn for ML operations, the system demonstrates a complete MLOps workflow from initial training through continuous monitoring and automated remediation.

## User Preferences

Preferred communication style: Simple, everyday language.

## System Architecture

### Multi-Agent Architecture Pattern

The system implements an autonomous agent architecture where specialized components operate independently but coordinate through a central orchestrator. Each agent has a single responsibility:

- **Monitoring Agent**: Tracks model performance metrics over time and maintains a rolling history of predictions
- **Drift Detection Agent**: Uses statistical tests (Kolmogorov-Smirnov) to identify distribution changes in input data and performance degradation
- **Retraining Agent**: Orchestrates the complete model retraining pipeline when drift exceeds thresholds
- **Deployment Agent**: Manages model versioning, backup, and production deployment with rollback capabilities
- **Reporter Agent**: Generates human-readable reports and maintains event logs

**Design Rationale**: The agent pattern enables modular development, independent testing, and easy extension. Each agent can be replaced or upgraded without affecting others.

### Configuration-Driven Design

All system behavior is controlled through a central YAML configuration file (`config/config.yaml`), including:
- Dataset selection and preprocessing parameters
- Model hyperparameters (Random Forest settings)
- Drift detection thresholds (p-value cutoffs, performance degradation limits)
- Monitoring intervals and baseline metrics
- File paths and versioning schemes

**Design Rationale**: Externalizing configuration allows non-developers to tune system behavior, simplifies environment-specific deployments, and prevents hardcoded values scattered throughout the codebase.

### Pipeline Architecture

The ML workflow is decomposed into discrete, reusable pipeline components:

1. **Preprocessing Pipeline** (`pipeline/preprocess.py`): Handles data loading, train-test splitting, and feature scaling using StandardScaler
2. **Training Pipeline** (`pipeline/train.py`): Manages Random Forest model training and validation
3. **Evaluation Pipeline** (`pipeline/evaluate.py`): Computes standardized metrics (accuracy, precision, recall, F1)

**Design Rationale**: Pipeline separation enables independent testing of each stage and allows partial workflow execution (e.g., evaluate without retraining).

### Centralized Logging System

A singleton logger (`utils/logger.py`) provides unified logging across all components with:
- Timestamped entries
- Configurable log levels (DEBUG, INFO, WARNING, ERROR)
- File-based persistence to `logs/app.log`
- Console and file output

**Design Rationale**: Centralized logging ensures consistent formatting, prevents duplicate log configurations, and provides a single audit trail for debugging and compliance.

### Model Versioning Strategy

Models are versioned using timestamp-based naming (`model_v{timestamp}.pkl`) with:
- Automatic backup of production model before deployment
- Version history tracking in deployment agent
- Ability to rollback to previous versions

**Design Rationale**: Timestamp versioning is simple, collision-free, and provides chronological ordering. Automated backups prevent data loss during deployments.

### Drift Detection Methodology

The system employs a two-pronged drift detection approach:

1. **Data Drift**: Kolmogorov-Smirnov test compares feature distributions between reference data and current data
2. **Performance Drift**: Direct comparison of model accuracy against baseline with configurable degradation thresholds

**Design Rationale**: Statistical tests catch distribution shifts before performance degrades, while performance monitoring provides definitive evidence of model degradation. The combination balances early warning with concrete impact.

### Event-Driven Reporting

The reporter agent maintains an in-memory event log throughout system execution, capturing:
- Initial training results
- Monitoring cycles
- Drift detection triggers
- Retraining executions
- Deployment actions
- Verification results

Reports are generated as text files with timestamps and include event summaries and detailed logs.

**Design Rationale**: Event-driven architecture creates an audit trail for regulatory compliance and debugging. In-memory storage during execution avoids I/O overhead, with batch writing at report generation.

## External Dependencies

### Core ML Framework
- **scikit-learn**: Provides Random Forest classifier, evaluation metrics, train-test splitting, and StandardScaler for feature normalization. Also supplies built-in datasets (iris, wine, breast_cancer, digits) for demonstration and testing.

### Scientific Computing Stack
- **numpy**: Array operations, numerical computations, and random number generation for drift simulation
- **pandas**: DataFrame-based data manipulation and feature management
- **scipy**: Statistical tests, specifically Kolmogorov-Smirnov test for distribution comparison

### Visualization
- **matplotlib**: Generates performance plots and drift visualization charts saved to the logs directory

### Serialization & Configuration
- **joblib**: Model persistence and loading (`.pkl` format)
- **pyyaml**: YAML configuration file parsing

### Python Standard Library
- **logging**: Foundation for centralized logging system
- **datetime**: Timestamps for versioning and event tracking
- **os/sys**: File system operations and path manipulation

All dependencies run locally without external API calls or cloud services, ensuring complete offline functionality.