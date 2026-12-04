from astropy.io.fits import Header


def recognize_product(headers: list[Header], start: int = 0) -> list[dict]:
    """Recognize selected scientific conventions from header evidence.

    Args:
        headers: Headers in HDU order.
        start: Zero-based index of the first HDU.

    Returns:
        Preliminary convention matches and their supporting keywords.
    """
    matches = []
    for index, header in enumerate(headers, start=start):
        if str(header.get("HDUCLASS", "")).strip().upper() == "OGIP":
            evidence = {key: header[key] for key in ("HDUCLASS", "HDUCLAS1", "HDUCLAS2", "HDUCLAS3") if key in header}
            matches.append({"hdu": index, "convention": "OGIP", "product": header.get("HDUCLAS1"), "evidence": evidence})

        for key in ("ESO PRO CATG", "PRODCATG"):
            if key in header:
                matches.append({"hdu": index, "convention": "ESO", "product": header[key], "evidence": {key: header[key]}})

    return matches
