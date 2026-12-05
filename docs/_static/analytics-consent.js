/* Documentation-only, opt-in GA4. No Google library before acceptance. */
(function () {
    "use strict";
    var source = document.currentScript;
    // Also stop older enabled HTML when it fetches this updated script.
    // Re-enabling requires a completed privacy review and fresh consent.
    var analyticsEnabled = false;
    var measurementId = "G-M1BVX552HZ";
    var disableKey = "ga-disable-" + measurementId;
    var storageKey = "neuroam-docs-analytics-consent-v1";
    var canonicalHost = "neuroam-studio.readthedocs.io";
    var lifetimeMs = 180 * 24 * 60 * 60 * 1000;

    if (window.__neuroamDocsAnalyticsInitialized) { return; }
    window.__neuroamDocsAnalyticsInitialized = true;
    window[disableKey] = true;
    if (!analyticsEnabled || !source || source.getAttribute("data-neuroam-analytics-enabled") !== "true" ||
            window.location.protocol !== "https:" || window.location.hostname !== canonicalHost ||
            (window.location.port && window.location.port !== "443")) { return; }

    var privacyUrl = new URL("../PRIVACY.html", source.src).href;
    var started = false;
    var choice = null;
    var banner, launcher, status;

    function readChoice() {
        if (window.location.search === "?neuroam_analytics=declined") { return "declined"; }
        try {
            var saved = JSON.parse(window.localStorage.getItem(storageKey));
            if (saved && (saved.choice === "accepted" || saved.choice === "declined") &&
                    typeof saved.expiresAt === "number" && Number.isFinite(saved.expiresAt) &&
                    saved.expiresAt > Date.now() && saved.expiresAt <= Date.now() + lifetimeMs) {
                return saved.choice;
            }
        } catch (_) { /* Storage may be unavailable. Default remains no consent. */ }
        return null;
    }

    function remember(value) {
        choice = value;
        try {
            window.localStorage.setItem(storageKey, JSON.stringify({choice: value, expiresAt: Date.now() + lifetimeMs}));
            return true;
        } catch (_) { return false; }
    }

    function clearOwnCookies() {
        try {
            document.cookie.split(";").forEach(function (part) {
                var name = part.split("=")[0].trim();
                if (!/^neuroamdocs_/.test(name)) { return; }
                ["", "; Domain=" + canonicalHost].forEach(function (domain) {
                    document.cookie = name + "=; Max-Age=0; Path=/" + domain + "; SameSite=Lax; Secure";
                });
            });
        } catch (_) { /* Browser cookie restrictions must not break the page. */ }
    }

    function canMeasurePage() {
        // Never intentionally measure searches, fragments, encoded identifiers,
        // email-like paths, preview roots or arbitrary non-document URLs.
        return !window.location.search && !window.location.hash &&
            /^\/en\/[A-Za-z0-9._-]+\/(?:[A-Za-z0-9_./-]*\.html)?$/.test(window.location.pathname);
    }

    function startAnalytics() {
        if (started || choice !== "accepted" || !canMeasurePage()) { return; }
        started = true;
        window[disableKey] = false;
        window.dataLayer = window.dataLayer || [];
        function gtag() { window.dataLayer.push(arguments); }
        // Basic consent: these are local queued commands, not requests. All
        // advertising permissions stay denied even after analytics acceptance.
        gtag("consent", "default", {
            analytics_storage: "denied", ad_storage: "denied",
            ad_user_data: "denied", ad_personalization: "denied"
        });
        gtag("consent", "update", {
            analytics_storage: "granted", ad_storage: "denied",
            ad_user_data: "denied", ad_personalization: "denied"
        });
        var safeLocation = "https://" + canonicalHost + window.location.pathname;
        var page = {page_location: safeLocation, page_referrer: "", page_title: "NeuroAM Studio documentation"};
        gtag("set", "page_location", page.page_location);
        gtag("set", "page_referrer", "");
        gtag("set", "page_title", page.page_title);
        gtag("set", "ads_data_redaction", true);
        gtag("set", "url_passthrough", false);
        gtag("js", new Date());
        // Exactly one destination config; the page view below is explicit.
        // This destination-specific form remains backward compatible per Google.
        gtag("config", measurementId, {
            send_page_view: false,
            page_location: page.page_location, page_referrer: "", page_title: page.page_title,
            ignore_referrer: true, allow_google_signals: false,
            allow_ad_personalization_signals: false,
            cookie_prefix: "neuroamdocs", cookie_domain: canonicalHost,
            cookie_expires: lifetimeMs / 1000, cookie_flags: "SameSite=Lax;Secure"
        });
        gtag("event", "page_view", page);
        var tag = document.createElement("script");
        tag.id = "neuroam-ga4-tag";
        tag.async = true;
        tag.referrerPolicy = "no-referrer";
        tag.src = "https://www.googletagmanager.com/gtag/js?id=" + measurementId;
        tag.onerror = function () {
            status.textContent = "Analytics could not load. The documentation remains available.";
        };
        document.head.appendChild(tag);
    }

    function showPreferences() {
        banner.hidden = false;
        launcher.setAttribute("aria-expanded", "true");
        banner.querySelector("h2").focus();
    }

    function finishChoice(saved) {
        status.textContent = "Analytics " + choice + "." +
            (saved ? " You can change this using Analytics settings." :
                " Your browser prevented remembering this choice; it applies to this page only.");
        banner.hidden = saved;
        launcher.setAttribute("aria-expanded", String(!saved));
        if (saved) { launcher.focus(); }
    }

    function decline(persist) {
        window[disableKey] = true;
        var wasStarted = started;
        var saved = persist ? remember("declined") : true;
        choice = "declined";
        clearOwnCookies();
        finishChoice(saved);
        if (wasStarted) {
            // Removing a script cannot unload its running code. Reload with the
            // disabled choice instead; do not send cookieless consent pings.
            var tag = document.getElementById("neuroam-ga4-tag");
            if (tag) { tag.remove(); }
            if (saved) { window.location.reload(); }
            else {
                // An old saved acceptance may still be readable when writing
                // fails. A same-site query opt-out prevents re-enabling it on
                // this replacement page even if all browser storage is blocked.
                window.location.replace("https://" + canonicalHost + window.location.pathname + "?neuroam_analytics=declined");
            }
        }
    }

    function element(kind, text, id, parent) {
        var node = document.createElement(kind);
        if (text) { node.textContent = text; }
        if (id) { node.id = id; }
        parent.appendChild(node);
        return node;
    }

    function initialize() {
        choice = readChoice();
        launcher = element("button", "Analytics settings", "neuroam-analytics-settings", document.body);
        launcher.type = "button";
        launcher.setAttribute("aria-controls", "neuroam-analytics-banner");
        launcher.setAttribute("aria-expanded", String(choice === null));
        launcher.addEventListener("click", showPreferences);
        banner = element("section", "", "neuroam-analytics-banner", document.body);
        banner.setAttribute("role", "region");
        banner.setAttribute("aria-labelledby", "neuroam-analytics-heading");
        var heading = element("h2", "Optional documentation analytics", "neuroam-analytics-heading", banner);
        heading.tabIndex = -1;
        element("p", "Allow Google Analytics to help us understand which documentation pages are used? Declining keeps this documentation fully available.", "", banner);
        var actions = element("div", "", "neuroam-analytics-actions", banner);
        var accept = element("button", "Accept analytics", "neuroam-analytics-accept", actions);
        accept.type = "button";
        accept.addEventListener("click", function () {
            var saved = remember("accepted");
            startAnalytics();
            finishChoice(saved);
        });
        var reject = element("button", "Decline analytics", "neuroam-analytics-decline", actions);
        reject.type = "button";
        reject.addEventListener("click", function () { decline(true); });
        var link = element("a", "Privacy details", "", actions);
        link.href = privacyUrl;
        status = element("p", "", "neuroam-analytics-status", document.body);
        status.setAttribute("role", "status");
        status.setAttribute("aria-live", "polite");
        if (window.location.search === "?neuroam_analytics=declined") {
            status.textContent = "Analytics is disabled for this page. Your browser prevented saving the changed preference.";
        }
        banner.hidden = choice !== null;
        if (choice === "accepted") { startAnalytics(); }
        else { clearOwnCookies(); }
        // A withdrawal in another open docs tab also stops this page.
        window.addEventListener("storage", function (event) {
            if ((event.key === storageKey || event.key === null) && readChoice() !== "accepted") {
                decline(false);
            }
        });
    }
    if (document.readyState === "loading") {
        document.addEventListener("DOMContentLoaded", initialize, {once: true});
    } else { initialize(); }
}());
