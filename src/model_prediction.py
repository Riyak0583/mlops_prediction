from src.logger import logger
def model_predictor(automl,X_test_transform):

    try:

        logger.info(f'Starting model prediction on unseen data')
        y_pred = automl.predict(X_test_transform)  

        logger.info(f'Model prediction completed successfully')
        return y_pred
    
    except Exception as e:
        logger.exception(f'Exception occurs {e}')
    raise
