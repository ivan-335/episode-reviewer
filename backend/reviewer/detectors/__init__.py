from reviewer.detectors import audio, character, continuity, story, visual


def run_all(ctx):
    return [c for mod in (character, continuity, visual, audio, story) for c in mod.detect(ctx)]
