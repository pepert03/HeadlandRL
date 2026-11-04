# Instala la clave SSH publica de este PC en la cuenta del CESGA (pide la contrasena una vez).
$pub = Get-Content "$HOME\.ssh\id_ed25519.pub"
$pub | ssh ft3 "mkdir -p ~/.ssh && chmod 700 ~/.ssh && cat >> ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys && echo CLAVE INSTALADA"
