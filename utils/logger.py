import logging
import sys


def setup_logger(name, level=logging.INFO):
    logger = logging.getLogger(name=name)
    # handler = logging.StreamHandler(sys.stdout)
    # formatter = logging.Formatter("[%(name)s] ")
    # handler.setFormatter(formatter)
    # handler.terminator = ""
    # logger.addHandler(handler)
    logger.setLevel(level)
    return logger