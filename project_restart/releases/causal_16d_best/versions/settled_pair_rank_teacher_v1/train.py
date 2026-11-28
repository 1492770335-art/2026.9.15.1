"""Fit selected models on the first 16 dates and build their forward-only training streams."""
from runtime import range_parser,run_range

if __name__=='__main__':
    run_range(range_parser(__doc__).parse_args(),'train')
