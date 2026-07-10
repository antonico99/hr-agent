# Data Security and Acceptable Use Policy

Document ID: POL-005
Version: 4.2
Last Updated: 2026-03-05
Owner: IT Security

## 1. Data Classification

Company data is classified into three tiers:
- **Public**: Approved for external release (marketing materials, published job postings).
- **Internal**: Default classification for most working documents; not for external sharing without approval.
- **Restricted**: Customer PII, financial records, source code for proprietary robotics control systems, and unreleased product designs. Restricted data requires additional access controls and may only be accessed from Company-managed devices connected via VPN.

## 2. Remote and Cross-Border Access

Restricted-tier systems may only be accessed from within Switzerland, the EU, or the EFTA area, or from an approved workation country per the Remote Work Policy (POL-002), and only via the Company VPN with multi-factor authentication enabled. Access attempts from non-approved countries are automatically blocked and generate a security alert requiring IT Security review.

## 3. Device Requirements

All devices accessing Internal or Restricted data must have full-disk encryption enabled, automatic OS updates turned on, and Company-managed endpoint protection installed. Personal devices ("BYOD") may access email and calendar only; Restricted systems may never be accessed from a personal device.

## 4. Password and Authentication

Multi-factor authentication (MFA) is mandatory for all Company accounts. Passwords must be at least 14 characters and are rotated every 12 months for accounts with access to Restricted data. Shared accounts are prohibited except for designated service accounts approved by IT Security.

## 5. Incident Reporting

Any suspected data breach, lost device, phishing attempt, or unauthorized access must be reported to security@northwindrobotics.example within 24 hours of discovery. Failure to report a known incident in a timely manner is itself a policy violation independent of the underlying incident.

## 6. Third-Party Tools and AI Systems

Use of external AI tools (chatbots, code assistants, generative AI) with Internal or Restricted data requires the tool to be on the IT-approved vendor list with an active data processing agreement. Pasting Restricted data (e.g., customer records, unreleased designs) into non-approved AI tools is a serious policy violation and must be reported as a potential data incident.

## 7. Enforcement

Violations of this policy may result in disciplinary action up to and including termination, depending on severity, and in cases involving Restricted data exposure, may be escalated to Legal and, where required by law, to the Swiss Federal Data Protection and Information Commissioner (FDPIC).

## 8. Email, Messaging, and File Sharing

Company email and the approved internal messaging platform are the default channels for Internal-tier business communication. Restricted-tier data must never be sent via personal email accounts, personal messaging apps, or unencrypted file transfer services. File sharing with external parties (customers, vendors, candidates) must use the Company's approved secure file-sharing platform, which applies access expiration and download logging automatically; ad hoc sharing via personal cloud storage links is not permitted for anything above Public-tier data.

## 9. Physical Security

Company-managed devices must be locked (screen-locked or fully powered off) whenever unattended, including in the office. Restricted-tier documents in physical form (printed materials, whiteboards with proprietary designs) must not be left visible in shared or client-facing spaces and should be securely disposed of (shredded, not simply discarded) once no longer needed. Visitors to Company offices must be escorted at all times in areas where Restricted-tier work is visibly in progress (e.g., hardware labs).

## 10. Third-Party and Vendor Access

External vendors or contractors requiring access to Internal-tier systems must have a signed data processing agreement or non-disclosure agreement on file with Legal before access is provisioned, and access is scoped to the minimum necessary for the engagement ("least privilege"). Vendor access to Restricted-tier systems requires additional IT Security review and is time-limited by default, requiring explicit renewal rather than remaining open-ended. IT Security conducts periodic access reviews to identify and revoke vendor accounts that are no longer active or necessary.

## 11. Frequently Asked Questions

**Can I use a personal password manager for Company account passwords?** The Company provides an approved password manager for all employees; using a personal, unmanaged password manager for Company credentials is discouraged because it falls outside Company visibility in the event of an incident, though it is not strictly prohibited for non-Restricted accounts. Restricted-tier account credentials must use the Company-provided password manager.

**I accidentally sent an Internal-tier document to the wrong external recipient — what should I do?** This is a reportable incident under Section 5. Report it to security@northwindrobotics.example within 24 hours even if you believe the recipient has since deleted it; IT Security will advise on next steps, which may include requesting deletion confirmation from the recipient.

**Does the Restricted-tier VPN and location requirement in Section 2 apply to viewing data on a Company phone?** Yes, the same access rules apply regardless of device type; a Company-managed phone accessing Restricted-tier systems must still connect via VPN from an approved location.

**Are AI coding assistants covered under Section 6?** Yes, any AI tool that processes Company code or data — including AI-assisted IDEs and code review tools — falls under the same approved-vendor and data processing agreement requirement as chatbots and other generative AI tools.
