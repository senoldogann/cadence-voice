"""Speech and language providers: which ones a call may use (``spec``, pure) and how they are
turned into LiveKit objects (``build``, the adapter). Importing this package imports neither, so
the pure core can use ``cadence.providers.spec`` without pulling in LiveKit."""
