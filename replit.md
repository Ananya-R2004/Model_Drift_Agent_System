# Model Drift Remediation Agent System

## Overview

An automated ML operations system that monitors deployed machine learning models for performance degradation and data distribution changes. When drift is detected, the system automatically retrains models using fresh data, redeploys the improved version, and generates comprehensive reports of all actions taken. Built entirely in Python using scikit-learn for ML operations, the system demonstrates a complete MLOps workflow from initial training through continuous monitoring and automated remediation.

## Recent Changes (2025-11-30)

- **Advanced Drift Detection**: Added KL Divergence, Jensen-Shannon Distance, Wasserstein Distance, and PSI metrics with combined scoring
- **Multi-Channel Notifications**: Added email (SMTP), SMS (simulated), Slack, and Discord webhook alerts
- **Alert Integration**: All agents now send alerts on key events (drift detection, retraining, deployment)
- **Configuration Expansion**: New thresholds for all drift metrics and notification settings

## User Preferences

Preferred communication style: Simple, everyday language.

## System Architecture

### Multi-Agent Architecture Pattern

The system implements an autonomous agent architecture where specialized components operate independently but coordinate through a central orchestrator. Each agent has a single responsibility:

- **Monitoring Agent**: Tracks model performance metrics over time and maintains a rolling history of predictions
- **Drift Detection Agent**: Uses multiple statistical tests (KS, KL Divergence, Jensen-Shannon, Wasserstein, PSI) to identify distribution changes in input data and performance degradation. Sends email/SMS alerts when drift is detected.
- **Retraining Agent**: Orchestrates the complete model retraining pipeline when drift exceeds thresholds. Sends alerts on start and completion.
- **Deployment Agent**: Manages model versioning, backup, and production deployment with rollback capabilities. Sends alerts on deployment success or failure.
- **Reporter Agent**: Generates human-readable reports, maintains event logs, and sends Slack/Discord notifications.

**Design Rationale**: The agent pattern enables modular development, independent testing, and easy extension. Each agent can be replaced or upgraded without affecting others.

### Configuration-Driven Design

All system behavior is controlled through a central YAML configuration file (`config/config.yaml`), including:
- Dataset selection and preprocessing parameters
- Model hyperparameters (Random Forest settings)
- Drift detection thresholds (p-value cutoffs, performance degradation limits, KL/JS/Wasserstein/PSI thresholds)
- Monitoring intervals and baseline metrics
- Notification settings (email, SMS, webhooks)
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

### Multi-Channel Notification System

The notification module (`notifications/`) provides alerts through multiple channels:

1. **Email Alerts** (`email_alerts.py`): Uses Python's smtplib for SMTP-based email notifications. Disabled by default; requires SMTP credentials in config.
2. **SMS Alerts** (`sms_alerts.py`): Console-based simulation that logs SMS messages. Ready for integration with SMS providers.
3. **Webhook Alerts** (`webhook_alerts.py`): Supports Slack and Discord webhook notifications. Disabled by default; requires webhook URLs in config.

All notification channels:
- Default to safe mock/disabled mode when credentials are not configured
- Are non-blocking (system continues even if notifications fail)
- Include configurable toggle settings per event type
- Provide formatted console output in mock mode for visibility

**Design Rationale**: Multi-channel notifications ensure stakeholders are informed through their preferred medium. Graceful fallback to mock mode prevents failures when credentials aren't available during development.

### Model Versioning Strategy

Models are versioned using timestamp-based naming (`model_v{timestamp}.pkl`) with:
- Automatic backup of production model before deployment
- Version history tracking in deployment agent
- Ability to rollback to previous versions

**Design Rationale**: Timestamp versioning is simple, collision-free, and provides chronological ordering. Automated backups prevent data loss during deployments.

### Drift Detection Methodology

The system employs a comprehensive drift detection approach using multiple metrics:

**Statistical Tests:**
1. **Kolmogorov-Smirnov Test**: Compares feature distributions between reference and current data (p-value based)
2. **KL Divergence**: Measures information loss when approximating reference distribution with current
3. **Jensen-Shannon Distance**: Symmetric, bounded version of KL divergence (0-1 range)
4. **Wasserstein Distance**: "Earth mover's distance" measuring minimum transport cost between distributions
5. **Population Stability Index (PSI)**: Quantifies distribution shift using binned comparison

**Performance Monitoring:**
- Direct comparison of model accuracy against baseline with configurable degradation thresholds

**Combined Scoring:**
The system computes a combined drift score (0-1) that weights all metrics and flags drift when any metric exceeds its threshold.

**Design Rationale**: Multiple metrics provide robust detection - statistical tests catch distribution shifts before performance degrades, while combined scoring ensures no single metric can be a false positive. This balances early warning with accuracy.

### Event-Driven Reporting

The reporter agent maintains an in-memory event log throughout system execution, capturing:
- Initial training results
- Monitoring cycles
- Drift detection triggers with detailed metrics
- Retraining executions
- Deployment actions
- Verification results

Reports are generated as text files with timestamps and include event summaries and detailed logs. Additionally, events are pushed to Slack/Discord webhooks in real-time.

**Design Rationale**: Event-driven architecture creates an audit trail for regulatory compliance and debugging. In-memory storage during execution avoids I/O overhead, with batch writing at report generation.

## External Dependencies

### Core ML Framework
- **scikit-learn**: Provides Random Forest classifier, evaluation metrics, train-test splitting, and StandardScaler for feature normalization. Also supplies built-in datasets (iris, wine, breast_cancer, digits) for demonstration and testing.

### Scientific Computing Stack
- **numpy**: Array operations, numerical computations, and random number generation for drift simulation
- **pandas**: DataFrame-based data manipulation and feature management
- **scipy**: Statistical tests including Kolmogorov-Smirnov test, and Wasserstein distance calculation

### Visualization
- **matplotlib**: Generates performance plots and drift visualization charts saved to the logs directory

### Serialization & Configuration
- **joblib**: Model persistence and loading (`.pkl` format)
- **pyyaml**: YAML configuration file parsing

### Python Standard Library
- **logging**: Foundation for centralized logging system
- **smtplib**: Email notification delivery (SMTP)
- **ssl**: Secure email connections
- **urllib/json**: Webhook HTTP requests
- **datetime**: Timestamps for versioning and event tracking
- **os/sys**: File system operations and path manipulation

All dependencies run locally without external API calls or cloud services (notifications default to mock mode), ensuring complete offline functionality.

## Enabling Notifications for Production

To enable real notifications, update `config/config.yaml`:

**Email (SMTP):**
```yaml
notifications:
  email:
    enabled: true
    smtp_server: "smtp.gmail.com"
    smtp_port: 587
    sender_email: "your-email@gmail.com"
    sender_password: "your-app-password"
    recipient_emails:
      - "team@example.com"
```

**Slack:**
```yaml
notifications:
  slack:
    enabled: true
    webhook_url: "https://hooks.slack.com/services/YOUR/WEBHOOK/URL"
```

**Discord:**
```yaml
notifications:
  discord:
    enabled: true
    webhook_url: "https://discord.com/api/webhooks/YOUR/WEBHOOK/URL"
```

All channels remain functional in mock mode when disabled, logging formatted alerts to the console for development visibility.
