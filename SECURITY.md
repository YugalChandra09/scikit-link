# Security policy

## Reporting a vulnerability

Please do not open a public issue for a security problem. Report it privately
through GitHub: open the
[Security tab](https://github.com/rodrigo-arenas/scikit-link/security) of the
repository and choose **Report a vulnerability**. Include what you found, how to
reproduce it and the output of `sklink.show_versions()`.

You will get an answer as soon as the report has been reviewed. Fixes are released
for the latest version.

## Scope

scikit-link is a library that runs inside your own Python process with your own
data. Models saved with `pickle` or `joblib` execute code when loaded: only load
files you trust.
