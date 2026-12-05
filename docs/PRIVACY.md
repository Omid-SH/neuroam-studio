# Documentation privacy and analytics

**GA4 collection is paused as of 4 December 2026.** Newly loaded documentation
pages do not start our Google Analytics tag, including for browsers with a
previously saved acceptance. Reload an older open tab to receive this change.
The pause does not erase previously collected analytics or existing browser
cookies, and does not control Read the Docs' own hosting services.

## Previous optional analytics configuration

The description below records the configuration before the pause. Its choice
controls are not displayed while the integration is disabled. Collection will
remain disabled while the responsible operator, notice and account settings
are reviewed; this page is not a statement of legal clearance.

When enabled, Google Analytics is optional on the public NeuroAM Studio documentation.
Choose **Accept analytics** or **Decline analytics** in the banner. Both choices
leave the documentation available. The **Analytics settings** button lets you
revisit your choice on an enabled public page.

Our GA4 tag (`G-M1BVX552HZ`) is not loaded before acceptance. Declining does not
load it or send our consent-only pings. A choice is stored in this site's browser
storage for up to 180 days. If storage is blocked, your choice still works for
the current page, but you may be asked again after navigation.

After acceptance, our code requests one page view with the documentation page
path, a fixed documentation title and an empty referrer. It does not intentionally
send names, email addresses, user IDs, search terms or URL query strings. Our
tag is disabled on local builds, pull-request previews, other hostnames, and
pages opened with a query string or fragment. Advertising consent stays denied;
Google signals and ad personalization are disabled by our tag settings.

GA4 can use first-party analytics cookies to estimate visits and sessions.
Our analytics cookies use the `neuroamdocs` prefix with an expiry of up to
180 days. Withdrawing acceptance disables our tag, removes its accessible
cookies and reloads the page to discard the loaded library. It cannot undo
data already transmitted. Clearing browser site data also resets the preference.

Google receives network information when its library and analytics requests
are used; see [how Google uses information from sites and apps that use its services](https://policies.google.com/technologies/partner-sites)
and [Google's privacy policy](https://policies.google.com/privacy).
GA4 account settings, including Enhanced Measurement, can add automatically
collected events beyond our explicit page view. Those settings are managed
separately from this documentation code; this page does not claim to verify
or sanitize every payload produced by Google's service.

Only visitors who accept and whose browsers permit analytics contribute to
these measurements, so they are partial usage estimates, not a complete count
of readers or users. Read the Docs separately operates this hosting service
and may provide its own analytics, addons or advertising; our choice controls
our GA4 tag, not the host's services. See
[Read the Docs privacy information](https://about.readthedocs.com/privacy-policy/).

This documentation integration adds no tracking to the Python package,
desktop application, simulations, local exports or GitHub repository.
