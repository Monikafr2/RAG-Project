__logo__ = r"""
                __ ________                           .___        _____
   ____   _____/  |\______ \_______ __ __  ____  _____|   | _____/ ____\____
  / ___\_/ __ \   __\    |  \_  __ \  |  \/ ___\/  ___/   |/    \   __\/  _ \
 / /_/  >  ___/|  | |    `   \  | \/  |  / /_/  >___ \|   |   |  \  | (  <_> )
 \___  / \___  >__|/_______  /__|  |____/\___  /____  >___|___|  /__|  \____/
/_____/      \/            \/           /_____/     \/         \/
"""

def logo(version: str):
    """
    Prints logo with version number
    Args:
         version (str): version number
    """
    n_max = max([len(e) for e in __logo__.split("\n")])
    n_version = len(version) + 1
    print(__logo__)
    print(f"{' '*(n_max - n_version)}v{version}")
