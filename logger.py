import logging
import os


def setup_logger(log_file="logs/app.log"):
    """
    Setup logger for the project
    
    Args:
        log_file (str): path to log file
    
    Returns:
        logger object
    """

    # Create logs folder if not exists
    log_dir = os.path.dirname(log_file)
    if log_dir != "" and not os.path.exists(log_dir):
        os.makedirs(log_dir)

    logger = logging.getLogger("BanknoteLogger")
    logger.setLevel(logging.INFO)

    # Avoid duplicate logs
    if logger.hasHandlers():
        logger.handlers.clear()

    # File handler
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.INFO)

    # Format
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s"
    )
    file_handler.setFormatter(formatter)

    logger.addHandler(file_handler)

    return logger


def log_info(logger, message):
    logger.info(message)


def log_warning(logger, message):
    logger.warning(message)


def log_error(logger, message):
    logger.error(message)

from logger import setup_logger, log_info, log_warning

logger = setup_logger()

log_info(logger, "System initialized")
log_info(logger, "Model loaded")
