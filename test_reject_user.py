
from app.admin import reject_user

ADMIN_ID = 99
USER_ID = 101

try:
    result = reject_user(ADMIN_ID, USER_ID)
    print(result)

except PermissionError as error:
    print("Permission denied:", error)

except Exception as error:
    print("Error:", error)
