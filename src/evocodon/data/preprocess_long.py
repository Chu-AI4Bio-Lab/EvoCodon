import argparse
from evocodon.data.preprocess import preprocess_table

def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--species-table', required=True)
    parser.add_argument('--max-len', type=int, default=2048)
    args = parser.parse_args(argv)
    print(preprocess_table(args.csv, args.output_dir, args.species_table, args.max_len, args.max_len))

if __name__ == '__main__':
    main()
