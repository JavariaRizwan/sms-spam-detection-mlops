# Release Notes

## Version 1.0.0

### Initial release

- Implemented the SMS spam classification API.
- Added health and prediction endpoints.
- Added baseline threshold 0.50 and candidate threshold 0.20.
- Added a 20-example golden dataset.
- Added candidate release approval and failing-candidate blocking.
- Logged two experiment runs with MLflow.
- Added request monitoring and PSI drift demonstration.
- Added pytest tests and GitHub Actions CI.

### Rollback and recovery demonstration

- Initial active configuration: candidate.
- Rolled back the active default configuration to baseline.
- Verified the health endpoint returned `active_model_version: baseline`.
- Verified a default prediction request used the baseline configuration.
- Both configurations use the same trained model with different thresholds.

### Notes

The golden dataset and simulated monitoring/drift batches are assignment demonstrations and should not be interpreted as production-scale validation.
