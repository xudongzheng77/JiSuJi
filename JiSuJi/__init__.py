from pyfiglet import Figlet

f = Figlet(font='starwars')
print(f.renderText('JiSuJi'))

from .logger_setup import setup_logger
# LOGGING
logger = setup_logger(__name__)
