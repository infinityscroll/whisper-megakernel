"""Checked application entry point. The wmk research API keeps its original defaults."""
import os

from wmk.endpoint import EndpointSession
from wmk.transcriber import Transcriber, TranscriptionResult

__all__ = ['load', 'EndpointSession', 'TranscriptionResult']


def load(*, encoder='openai', frontend=None, decoder='full') -> Transcriber:
    """Return one resident client. Preflight the actual loaded build before choosing.

    Only the ordered PRO development configuration qualified the short CPU
    frontend. The unmeasured desktop starts on portable + the original mel path.
    An explicit schedule is never replaced after a build or runtime failure.
    """
    from wmk.doctor import diagnose

    build = diagnose(role=os.environ.get('WMK_ROLE', 'release'),
                     preset=os.environ.get('WMK_PRESET', 'portable'))
    if frontend is None:
        if decoder == 'graph32':
            frontend = 'graph'
        elif (encoder == 'openai' and build['role'] == 'development' and build['preset'] == 'ordered'):
            frontend = 'short'
        else:
            frontend = 'eager'
    return Transcriber(encoder=encoder, frontend=frontend, decoder=decoder)
