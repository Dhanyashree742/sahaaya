
from app.admin import approve_user

ADMIN_ID = 99
USER_ID = 100

try:
    result = approve_user(ADMIN_ID, USER_ID)
    print(result)

except PermissionError as error:
    print("Permission denied:", error)

except Exception as error:
    print("Error:", error)
