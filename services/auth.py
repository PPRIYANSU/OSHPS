"""AuthService: optional sign-up / sign-in. Passwords are stored only as salted hashes."""
import re

from werkzeug.security import check_password_hash, generate_password_hash

from services.database import DuplicateUserError

USERNAME_RE = re.compile(r"^[A-Za-z0-9_]{3,30}$")
# A real hash used to keep timing similar when the username does not exist.
_DUMMY_HASH = generate_password_hash("not-a-real-password")


class AuthService:
    def __init__(self, db):
        self.db = db

    def register(self, username, password, confirm):
        """Return (errors, user). `errors` maps field -> message; empty means success."""
        username, errors = (username or "").strip(), {}
        if not USERNAME_RE.match(username):
            errors["username"] = "Username must be 3-30 characters: letters, numbers or underscore."
        if not (8 <= len(password or "") <= 128):
            errors["password"] = "Password must be 8 to 128 characters."
        elif password != (confirm or ""):
            errors["confirm"] = "The two passwords do not match."
        if errors:
            return errors, None
        try:
            uid = self.db.create_user(username, generate_password_hash(password))
        except DuplicateUserError:
            return {"username": "That username is already taken."}, None
        return {}, {"id": uid, "username": username}

    def authenticate(self, username, password):
        """Return the user dict or None. The error message never says which part was wrong."""
        user = self.db.get_user_by_username((username or "").strip())
        ok = check_password_hash(user["password_hash"] if user else _DUMMY_HASH, password or "")
        return {"id": user["id"], "username": user["username"]} if (user and ok) else None
