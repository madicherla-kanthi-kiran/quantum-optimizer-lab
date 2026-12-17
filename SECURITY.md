# Security

This is a local computation library with no network access, no
credentials and no persistent state. The CLI reads JSON files named on
the command line; treat untrusted input files as data only — matrices
are validated for shape and symmetry, and brute force refuses large
instances, but a huge dense matrix in JSON can still consume memory
proportional to its size. Report issues through the repository's issue
tracker.
