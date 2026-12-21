# Installs this PC's public SSH key in the CESGA account (asks for the password once).
$pub = Get-Content "$HOME\.ssh\id_ed25519.pub"
$pub | ssh ft3 "mkdir -p ~/.ssh && chmod 700 ~/.ssh && cat >> ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys && echo KEY INSTALLED"
