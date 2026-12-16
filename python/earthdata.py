# logs in to nasa earthdata which is what the opera radar downloads need. a token from .env is tried first and 
# then a username and password. the errors just say what to fix since a bad login is a common setup problem.

from __future__ import annotations

import os


class EarthdataAuthError(RuntimeError):
    pass


def make_session(username: str | None = None, password: str | None = None, token: str | None = None):
    """authenticated ASFSession; EARTHDATA_TOKEN wins over username/password."""
    import asf_search as asf
    token = token or (os.environ.get("EARTHDATA_TOKEN") or "").strip()
    session = asf.ASFSession()
    if token:
        try:
            return session.auth_with_token(token)
        except Exception as exc:
            raise EarthdataAuthError("Earthdata rejected EARTHDATA_TOKEN (they expire after 60 days). "
                                     "Make a new one at https://urs.earthdata.nasa.gov/user_tokens") from exc
    if not username or not password:
        raise EarthdataAuthError("No Earthdata credentials. Add EARTHDATA_TOKEN, or "
                                 "EARTHDATA_USERNAME and EARTHDATA_PASSWORD, to .env.")
    try:
        return session.auth_with_creds(username=username, password=password)
    except Exception as exc:
        raise EarthdataAuthError("Earthdata login failed. If your password has a `$`, wrap it in "
                                 "single quotes in .env, or use EARTHDATA_TOKEN instead.") from exc


def session_token(session) -> str | None:
    """token from the session, so downloads can share one login."""
    header = session.headers.get("Authorization", "")
    return header[7:] if header.startswith("Bearer ") else None  # drop "Bearer "
