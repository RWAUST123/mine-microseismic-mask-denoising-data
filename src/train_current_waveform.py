"""Current waveform-objective entry point; historical joint runs use their own objective."""
from train_mask_local import main


if __name__ == '__main__':
    main(default_objective='waveform',default_architecture='mask_chain')
