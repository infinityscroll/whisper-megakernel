"""Keep transcribe-only parameters out of the lower-level decode call."""
COMMON = dict(language='en', task='transcribe', temperature=0.0, without_timestamps=True,
              suppress_blank=True, beam_size=None, best_of=None, patience=None, prefix=None)
DECODE = dict(COMMON, fp16=True, suppress_tokens='-1', prompt=None, sample_len=None)
FILE = dict(condition_on_previous_text=False, initial_prompt=None, word_timestamps=False,
            no_speech_threshold=None, compression_ratio_threshold=None)
TRANSCRIBE = dict(COMMON, **FILE, fp16=True, suppress_tokens='-1', logprob_threshold=None, verbose=None)
FASTER = dict(COMMON, **FILE, beam_size=1, best_of=1, patience=1, suppress_tokens=[-1],
              vad_filter=False, log_prob_threshold=None, max_new_tokens=None, hotwords=None)
