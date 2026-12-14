#!/bin/sh
# make-cert.sh <folder>: the one certificate of the sign-in proxy (D6.1-21).
# An ECDSA P-256 key, SHA-256, 365 days, server authentication, and every name of PACKAGE_NAMES
# (a list with commas: localhost and 127.0.0.1 by default) as subject alternative names.
# It writes cert.pem, key.pem (mode 0600) and names.txt into the folder. A certificate that
# exists is kept, so a device that accepted it meets no new one at every start; a new one is made
# when there is none, when the names changed, or when fewer than 30 days are left.
# POSIX sh: it runs in the job proxy-cert, from the GovRAG image, and on the machine that runs the tests.
set -eu

folder=${1:?usage: make-cert.sh <folder>}
names=${PACKAGE_NAMES:?PACKAGE_NAMES is not set - run scripts/package.sh}
renew_before=2592000

# A name is a host name or an IPv4 address and nothing else, so no name can carry configuration.
alt=
old_ifs=$IFS
IFS=,
for name in $names; do
  case $name in
    '' | *[!A-Za-z0-9.-]*)
      echo "error: PACKAGE_NAMES holds a name that is not a host name or an address" >&2
      exit 1
      ;;
  esac
  case $name in
    *[!0-9.]*) kind=DNS ;;
    *) kind=IP ;;
  esac
  alt="${alt:+$alt,}$kind:$name"
done
IFS=$old_ifs
[ -n "$alt" ] || {
  echo "error: PACKAGE_NAMES is empty" >&2
  exit 1
}

if [ -f "$folder/cert.pem" ] && [ -f "$folder/key.pem" ] && [ -f "$folder/names.txt" ] \
  && [ "$(cat "$folder/names.txt")" = "$names" ] \
  && openssl x509 -in "$folder/cert.pem" -noout -checkend "$renew_before" >/dev/null 2>&1; then
  echo "certificate kept"
  exit 0
fi

umask 077
work=$(mktemp -d "$folder/.new.XXXXXX")
trap 'rm -rf "$work"' EXIT
cat >"$work/openssl.cnf" <<EOF
[req]
distinguished_name = dn
x509_extensions = ext
prompt = no
[dn]
CN = localhost
[ext]
subjectAltName = $alt
extendedKeyUsage = serverAuth
keyUsage = critical,digitalSignature
basicConstraints = CA:FALSE
EOF
openssl req -x509 -newkey ec -pkeyopt ec_paramgen_curve:prime256v1 -nodes -sha256 -days 365 \
  -config "$work/openssl.cnf" -keyout "$work/key.pem" -out "$work/cert.pem" >/dev/null 2>&1
chmod 600 "$work/key.pem"
chmod 644 "$work/cert.pem"
mv "$work/key.pem" "$folder/key.pem"
mv "$work/cert.pem" "$folder/cert.pem"
printf '%s\n' "$names" >"$folder/names.txt"
echo "certificate made for: $names"
openssl x509 -in "$folder/cert.pem" -noout -fingerprint -sha256
