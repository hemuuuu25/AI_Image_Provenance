import database as db
import provenance


def main():

    db.init_db("data/verification.db")

    total = 0

    with db.get_conn() as conn:

        images = db.list_all_images(conn)

        print(
            f"Comparing {len(images)} images..."
        )

        for image in images:

            matches = provenance.find_and_record_matches(
                conn,
                image
            )

            total += len(matches)

            print(
                f"Image #{image['id']}: "
                f"{len(matches)} matches"
            )

    print()
    print(
        f"Finished. Total provenance matches recorded: {total}"
    )


if __name__ == "__main__":
    main()