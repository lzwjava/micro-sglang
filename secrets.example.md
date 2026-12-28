# secrets.example.md — template, safe to commit

Copy to `secrets.local.md` and fill in real values. `secrets.local.*` is gitignored,
so tokens/hosts never get committed.

```bash
cp secrets.example.md secrets.local.md && chmod 600 secrets.local.md
```

## SSH tunnel to the remote GPU box

```bash
ssh -p <SSH_PORT> <USER>@<HOST> -L 8080:localhost:8000
# or via the wrapper (reads server.sh):  ./server.sh
```

## Cloudflare API token verify

```bash
curl -sS -X GET "https://api.cloudflare.com/client/v4/accounts/<ACCOUNT_ID>/tokens/verify" \
  -H "Authorization: Bearer <CF_API_TOKEN>" | python3 -m json.tool
```

Expected: `{"success": true, "result": {"status": "active", ...}}`.
A `502` / "Server unavailable" is a Cloudflare-side outage, not a bad token —
retry a few minutes later before rotating anything.
