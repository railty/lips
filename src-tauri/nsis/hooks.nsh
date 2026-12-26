!macro NSIS_HOOK_PREUNINSTALL
  MessageBox MB_YESNO|MB_ICONQUESTION \
    "Also remove downloaded Python runtime and FLARE models from AppData?$\r$\n$\r$\n($APPDATA\com.speechless.win)" \
    IDNO skip_speechless_data
    RMDir /r "$APPDATA\com.speechless.win\runtime"
    RMDir /r "$APPDATA\com.speechless.win\models"
    RMDir "$APPDATA\com.speechless.win"
  skip_speechless_data:
!macroend
