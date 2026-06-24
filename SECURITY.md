# Security Policy

## Supported Versions

| Version | Supported |
|---|---|
| 1.x | ✅ |
| < 1.0 | ❌ |

## Reporting a Vulnerability

**Do not open a public issue for security vulnerabilities.**

Report privately via GitHub's **Security → Report a vulnerability**, or email
`security@your-domain.com`. Include reproduction steps and impact assessment.
We acknowledge within 48 hours and aim to patch critical issues within 7 days.

## Security Practices

- JWT authentication on all API endpoints (configurable enforcement via `REQUIRE_AUTH`)
- Environment-variable secrets management (no hardcoded credentials)
- Rate limiting (200 req/min default via `slowapi`)
- Bandit static analysis in CI
- Pydantic input validation on all request schemas
- No `eval()` / dynamic code execution of external input
- Kafka producer/consumer use `acks=all` for durability, no plaintext credentials in topics

## Deployment Security Checklist

- [ ] Change `JWT_SECRET_KEY` to a cryptographically random value
- [ ] Set `REQUIRE_AUTH=true` in production
- [ ] Use managed secrets (AWS Secrets Manager / GCP Secret Manager / Azure Key Vault)
- [ ] Enable HTTPS via load balancer / reverse proxy
- [ ] Restrict PostgreSQL/Redis/Kafka to private VPC network
- [ ] Set specific CORS origins (not `*`) for production frontends
- [ ] Enable Kafka SASL/SSL for production clusters
- [ ] Rotate API keys for external services (OpenWeather, Maps) regularly
