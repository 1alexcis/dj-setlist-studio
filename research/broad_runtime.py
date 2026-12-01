"""Serve the frozen CV-selected audio model without fitting anything at query time."""

from pathlib import Path
import tempfile

import numpy as np
import soundfile as sf

from audio_ml import extract_features, normalized
from broad_encoders import embed_paths, load
from broad_transforms import RetrievalTransform
from representations import fuse


class BroadRuntime:
    def __init__(self, folder, spec, role='unsupervised'):
        self.folder, self.spec, self.encoders = Path(folder) / role, spec, {}

    def encode(self, samples, engine, source_path=None):
        if self.spec.get('type') == 'current': return engine.encode(samples, 'improved')
        spec = self.spec.get('music', self.spec)
        representation = spec['representation']
        if representation == 'features':
            raw = extract_features(samples)[None, :]
        else:
            name = 'mert95' if representation.startswith('mert_') else representation
            if name not in self.encoders: self.encoders[name] = load(name)
            if source_path is None:
                # Other programmatic callers supply the historical 16k waveform.
                # The live upload route supplies its native-bandwidth decoded file.
                with tempfile.TemporaryDirectory(prefix='dj-query-') as temporary:
                    path = Path(temporary) / 'query.wav'
                    sf.write(path, samples, 16000, subtype='FLOAT')
                    raw = embed_paths(self.encoders[name], [path], name)
            else: raw = embed_paths(self.encoders[name], [Path(source_path)], name)
            if name == 'mert95':
                raw = normalized(raw[:, 1:13].mean(axis=1)) if representation == 'mert_mean' else raw[:, int(representation.removeprefix('mert_layer'))]
        music = RetrievalTransform.load(self.folder / 'music_transform.npz').transform(raw)
        if self.spec.get('type') != 'fusion': return music
        teacher = RetrievalTransform.load(self.folder / 'current_teacher.npz').transform(engine.encode(samples, 'pretrained'))
        features = RetrievalTransform.load(self.folder / 'current_features.npz').transform(extract_features(samples)[None, :])
        return fuse(music, fuse(teacher, features, .5), self.spec['weight'])
