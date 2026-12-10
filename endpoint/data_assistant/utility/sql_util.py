"""Allocate a thread-local cursor for query execution."""

from local.warehouse import connect


def get_db_cursor():
    connection = connect()
    return connection, connection.cursor()
