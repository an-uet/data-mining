"""Build the normal memory bank, threshold and scale of each category once.

    python demo/build_banks.py [--categories cable screw] [--force]
"""
import argparse
import time

from engine import (ART, BANKS, CATEGORIES, Bank, Encoder, normal_train_split, read_json,
                    save_bank)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--categories', nargs='+', default=CATEGORIES, choices=CATEGORIES)
    p.add_argument('--device', default='cuda')
    p.add_argument('--force', action='store_true', help='rebuild banks that already exist')
    args = p.parse_args()

    cfg = read_json(ART / 'extraction.json')
    encoder = Encoder(cfg['mode'], args.device)
    for category in args.categories:
        if (BANKS / (category + '.npz')).exists() and not args.force:
            print(category, 'exists, skipped', flush=True)
            continue
        start = time.time()
        bank_paths, calibration_paths = normal_train_split(category)
        bank = Bank(encoder, bank_paths, max_patches=cfg['max_patches'])
        bank.calibrate(calibration_paths)
        save_bank(bank, category)
        print('%s: %d reference + %d calibration images, tau=%.4f, %.0f s'
              % (category, len(bank_paths), len(calibration_paths), bank.tau,
                 time.time() - start), flush=True)


if __name__ == '__main__':
    main()
