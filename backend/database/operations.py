from __future__ import annotations

from datetime import datetime
from typing import Iterable, List, Optional, Sequence

from sqlalchemy import Select, and_, delete, func, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from .database import transactional_session, get_session
from .models import ChatHistory, Document, Proposal, ProposalSection, RFP


# ---------- Documents ----------
async def create_document(
    name: str,
    file_path: str,
    document_type: str,
    file_size: Optional[int] = None,
    metadata: Optional[dict] = None,
    embedding_status: str = "pending",
    session: Optional[AsyncSession] = None,
) -> Document:
    doc = Document(
        name=name,
        file_path=file_path,
        document_type=document_type,
        file_size=file_size,
        metadata=metadata or {},
        embedding_status=embedding_status,
    )
    if session is None:
        async with transactional_session() as s:
            s.add(doc)
            await s.flush()
            await s.refresh(doc)
            return doc
    session.add(doc)
    await session.flush()
    await session.refresh(doc)
    return doc


async def get_document(doc_id: int, session: Optional[AsyncSession] = None) -> Optional[Document]:
    stmt = select(Document).where(Document.id == doc_id)
    if session is None:
        async with get_session() as s:
            res = await s.execute(stmt)
            return res.scalar_one_or_none()
    res = await session.execute(stmt)
    return res.scalar_one_or_none()


async def get_document_by_file_path(
    file_path: str, session: Optional[AsyncSession] = None
) -> Optional[Document]:
    stmt = select(Document).where(Document.file_path == file_path)
    if session is None:
        async with get_session() as s:
            res = await s.execute(stmt)
            return res.scalar_one_or_none()
    res = await session.execute(stmt)
    return res.scalar_one_or_none()


async def list_documents(
    *,
    document_type: Optional[str] = None,
    embedding_status: Optional[str] = None,
    search: Optional[str] = None,
    limit: int = 100,
    offset: int = 0,
    session: Optional[AsyncSession] = None,
) -> List[Document]:
    conditions = []
    if document_type:
        conditions.append(Document.document_type == document_type)
    if embedding_status:
        conditions.append(Document.embedding_status == embedding_status)
    if search:
        like = f"%{search}%"
        conditions.append(or_(Document.name.ilike(like), Document.file_path.ilike(like)))
    stmt: Select = select(Document)
    if conditions:
        stmt = stmt.where(and_(*conditions))
    stmt = stmt.order_by(Document.upload_date.desc()).limit(limit).offset(offset)

    if session is None:
        async with get_session() as s:
            res = await s.execute(stmt)
            return list(res.scalars().all())
    res = await session.execute(stmt)
    return list(res.scalars().all())


async def update_document(
    doc_id: int,
    *,
    name: Optional[str] = None,
    document_type: Optional[str] = None,
    file_size: Optional[int] = None,
    metadata: Optional[dict] = None,
    embedding_status: Optional[str] = None,
    session: Optional[AsyncSession] = None,
) -> Optional[Document]:
    async def _update(s: AsyncSession) -> Optional[Document]:
        doc = await get_document(doc_id, session=s)
        if not doc:
            return None
        if name is not None:
            doc.name = name
        if document_type is not None:
            doc.document_type = document_type
        if file_size is not None:
            doc.file_size = file_size
        if metadata is not None:
            doc.metadata_json = metadata
        if embedding_status is not None:
            doc.embedding_status = embedding_status
        await s.flush()
        await s.refresh(doc)
        return doc

    if session is None:
        async with transactional_session() as s:
            return await _update(s)
    return await _update(session)


async def delete_document(doc_id: int, session: Optional[AsyncSession] = None) -> bool:
    stmt = delete(Document).where(Document.id == doc_id)
    if session is None:
        async with transactional_session() as s:
            res = await s.execute(stmt)
            return res.rowcount > 0
    res = await session.execute(stmt)
    return res.rowcount > 0


# ---------- RFPs ----------
async def create_rfp(
    title: str,
    file_path: str,
    *,
    deadline: Optional[datetime] = None,
    status: str = "uploaded",
    description: Optional[str] = None,
    extracted_questions: Optional[dict] = None,
    session: Optional[AsyncSession] = None,
) -> RFP:
    rfp = RFP(
        title=title,
        file_path=file_path,
        deadline=deadline,
        status=status,
        description=description,
        extracted_questions=extracted_questions or {},
    )
    if session is None:
        async with transactional_session() as s:
            s.add(rfp)
            await s.flush()
            await s.refresh(rfp)
            return rfp
    session.add(rfp)
    await session.flush()
    await session.refresh(rfp)
    return rfp


async def get_rfp(rfp_id: int, session: Optional[AsyncSession] = None) -> Optional[RFP]:
    stmt = select(RFP).where(RFP.id == rfp_id)
    if session is None:
        async with get_session() as s:
            res = await s.execute(stmt)
            return res.scalar_one_or_none()
    res = await session.execute(stmt)
    return res.scalar_one_or_none()


async def get_rfp_by_file_path(file_path: str, session: Optional[AsyncSession] = None) -> Optional[RFP]:
    stmt = select(RFP).where(RFP.file_path == file_path)
    if session is None:
        async with get_session() as s:
            res = await s.execute(stmt)
            return res.scalar_one_or_none()
    res = await session.execute(stmt)
    return res.scalar_one_or_none()


async def list_rfps(
    *, status: Optional[str] = None, limit: int = 100, offset: int = 0, session: Optional[AsyncSession] = None
) -> List[RFP]:
    stmt = select(RFP)
    if status:
        stmt = stmt.where(RFP.status == status)
    stmt = stmt.order_by(RFP.upload_date.desc()).limit(limit).offset(offset)
    if session is None:
        async with get_session() as s:
            res = await s.execute(stmt)
            return list(res.scalars().all())
    res = await session.execute(stmt)
    return list(res.scalars().all())


async def update_rfp(
    rfp_id: int,
    *,
    title: Optional[str] = None,
    status: Optional[str] = None,
    description: Optional[str] = None,
    extracted_questions: Optional[dict] = None,
    deadline: Optional[datetime] = None,
    session: Optional[AsyncSession] = None,
) -> Optional[RFP]:
    async def _update(s: AsyncSession) -> Optional[RFP]:
        rfp = await get_rfp(rfp_id, session=s)
        if not rfp:
            return None
        if title is not None:
            rfp.title = title
        if status is not None:
            rfp.status = status
        if description is not None:
            rfp.description = description
        if extracted_questions is not None:
            rfp.extracted_questions = extracted_questions
        if deadline is not None:
            rfp.deadline = deadline
        await s.flush()
        await s.refresh(rfp)
        return rfp

    if session is None:
        async with transactional_session() as s:
            return await _update(s)
    return await _update(session)


async def delete_rfp(rfp_id: int, session: Optional[AsyncSession] = None) -> bool:
    stmt = delete(RFP).where(RFP.id == rfp_id)
    if session is None:
        async with transactional_session() as s:
            res = await s.execute(stmt)
            return res.rowcount > 0
    res = await session.execute(stmt)
    return res.rowcount > 0


# ---------- Proposals ----------
async def get_next_proposal_version(rfp_id: int, session: AsyncSession) -> int:
    stmt = select(func.max(Proposal.version)).where(Proposal.rfp_id == rfp_id)
    res = await session.execute(stmt)
    max_ver = res.scalar() or 0
    return max_ver + 1


async def create_proposal(
    rfp_id: int,
    title: str,
    content: str,
    *,
    status: str = "Draft",
    metadata: Optional[dict] = None,
    version: Optional[int] = None,
    session: Optional[AsyncSession] = None,
) -> Proposal:
    async def _create(s: AsyncSession) -> Proposal:
        ver = version if version is not None else await get_next_proposal_version(rfp_id, s)
        proposal = Proposal(
            rfp_id=rfp_id,
            version=ver,
            title=title,
            content=content,
            status=status,
            metadata_json=metadata or {},
        )
        s.add(proposal)
        await s.flush()
        await s.refresh(proposal)
        return proposal

    if session is None:
        async with transactional_session() as s:
            return await _create(s)
    return await _create(session)


async def get_proposal(proposal_id: int, session: Optional[AsyncSession] = None) -> Optional[Proposal]:
    stmt = select(Proposal).where(Proposal.id == proposal_id)
    if session is None:
        async with get_session() as s:
            res = await s.execute(stmt)
            return res.scalar_one_or_none()
    res = await session.execute(stmt)
    return res.scalar_one_or_none()


async def list_proposals_by_rfp(
    rfp_id: int, *, limit: int = 100, offset: int = 0, session: Optional[AsyncSession] = None
) -> List[Proposal]:
    stmt = (
        select(Proposal)
        .where(Proposal.rfp_id == rfp_id)
        .order_by(Proposal.version.desc())
        .limit(limit)
        .offset(offset)
    )
    if session is None:
        async with get_session() as s:
            res = await s.execute(stmt)
            return list(res.scalars().all())
    res = await session.execute(stmt)
    return list(res.scalars().all())


async def update_proposal(
    proposal_id: int,
    *,
    title: Optional[str] = None,
    content: Optional[str] = None,
    status: Optional[str] = None,
    metadata: Optional[dict] = None,
    session: Optional[AsyncSession] = None,
) -> Optional[Proposal]:
    async def _update(s: AsyncSession) -> Optional[Proposal]:
        prop = await get_proposal(proposal_id, session=s)
        if not prop:
            return None
        if title is not None:
            prop.title = title
        if content is not None:
            prop.content = content
        if status is not None:
            prop.status = status
        if metadata is not None:
            prop.metadata_json = metadata
        await s.flush()
        await s.refresh(prop)
        return prop

    if session is None:
        async with transactional_session() as s:
            return await _update(s)
    return await _update(session)


async def delete_proposal(proposal_id: int, session: Optional[AsyncSession] = None) -> bool:
    stmt = delete(Proposal).where(Proposal.id == proposal_id)
    if session is None:
        async with transactional_session() as s:
            res = await s.execute(stmt)
            return res.rowcount > 0
    res = await session.execute(stmt)
    return res.rowcount > 0


# ---------- Chat History ----------
async def add_chat_entry(
    rfp_id: int,
    user_message: str,
    assistant_response: str,
    citations: Optional[dict] = None,
    session: Optional[AsyncSession] = None,
) -> ChatHistory:
    entry = ChatHistory(
        rfp_id=rfp_id,
        user_message=user_message,
        assistant_response=assistant_response,
        citations=citations or {},
    )
    if session is None:
        async with transactional_session() as s:
            s.add(entry)
            await s.flush()
            await s.refresh(entry)
            return entry
    session.add(entry)
    await session.flush()
    await session.refresh(entry)
    return entry


async def get_chat_history_by_rfp(
    rfp_id: int, *, limit: int = 50, session: Optional[AsyncSession] = None
) -> List[ChatHistory]:
    stmt = (
        select(ChatHistory)
        .where(ChatHistory.rfp_id == rfp_id)
        .order_by(ChatHistory.timestamp.desc())
        .limit(limit)
    )
    if session is None:
        async with get_session() as s:
            res = await s.execute(stmt)
            return list(res.scalars().all())
    res = await session.execute(stmt)
    return list(res.scalars().all())


async def clear_chat_history(rfp_id: int, session: Optional[AsyncSession] = None) -> int:
    stmt = delete(ChatHistory).where(ChatHistory.rfp_id == rfp_id)
    if session is None:
        async with transactional_session() as s:
            res = await s.execute(stmt)
            return res.rowcount or 0
    res = await session.execute(stmt)
    return res.rowcount or 0


# ---------- Proposal Sections ----------
async def create_proposal_section(
    proposal_id: int,
    section_name: str,
    content: str,
    order: int,
    session: Optional[AsyncSession] = None,
) -> ProposalSection:
    section = ProposalSection(
        proposal_id=proposal_id, section_name=section_name, content=content, order=order
    )
    if session is None:
        async with transactional_session() as s:
            s.add(section)
            await s.flush()
            await s.refresh(section)
            return section
    session.add(section)
    await session.flush()
    await session.refresh(section)
    return section


async def update_proposal_section(
    section_id: int,
    *,
    section_name: Optional[str] = None,
    content: Optional[str] = None,
    order: Optional[int] = None,
    session: Optional[AsyncSession] = None,
) -> Optional[ProposalSection]:
    async def _update(s: AsyncSession) -> Optional[ProposalSection]:
        stmt = select(ProposalSection).where(ProposalSection.id == section_id)
        res = await s.execute(stmt)
        section = res.scalar_one_or_none()
        if not section:
            return None
        if section_name is not None:
            section.section_name = section_name
        if content is not None:
            section.content = content
        if order is not None:
            section.order = order
        await s.flush()
        await s.refresh(section)
        return section

    if session is None:
        async with transactional_session() as s:
            return await _update(s)
    return await _update(session)


async def list_proposal_sections_by_proposal(
    proposal_id: int,
    *,
    session: Optional[AsyncSession] = None,
) -> List[ProposalSection]:
    stmt = (
        select(ProposalSection)
        .where(ProposalSection.proposal_id == proposal_id)
        .order_by(ProposalSection.order.asc(), ProposalSection.id.asc())
    )
    if session is None:
        async with get_session() as s:
            res = await s.execute(stmt)
            return list(res.scalars().all())
    res = await session.execute(stmt)
    return list(res.scalars().all())


async def delete_proposal_section(section_id: int, session: Optional[AsyncSession] = None) -> bool:
    stmt = delete(ProposalSection).where(ProposalSection.id == section_id)
    if session is None:
        async with transactional_session() as s:
            res = await s.execute(stmt)
            return res.rowcount > 0
    res = await session.execute(stmt)
    return res.rowcount > 0


async def reorder_sections(
    proposal_id: int, new_order: List[int], session: Optional[AsyncSession] = None
) -> None:
    async def _reorder(s: AsyncSession) -> None:
        stmt = select(ProposalSection).where(ProposalSection.proposal_id == proposal_id)
        res = await s.execute(stmt)
        sections = {sec.id: sec for sec in res.scalars().all()}
        for idx, section_id in enumerate(new_order):
            if section_id in sections:
                sections[section_id].order = idx
        await s.flush()

    if session is None:
        async with transactional_session() as s:
            await _reorder(s)
            return
    await _reorder(session)


# ---------- Search & Relationships ----------
async def search_documents(
    query: str, *, limit: int = 50, session: Optional[AsyncSession] = None
) -> List[Document]:
    like = f"%{query}%"
    stmt = select(Document).where(or_(Document.name.ilike(like), Document.file_path.ilike(like))).limit(limit)
    if session is None:
        async with get_session() as s:
            res = await s.execute(stmt)
            return list(res.scalars().all())
    res = await session.execute(stmt)
    return list(res.scalars().all())


async def get_proposals_for_rfp(rfp_id: int, session: Optional[AsyncSession] = None) -> List[Proposal]:
    return await list_proposals_by_rfp(rfp_id, session=session)


async def update_document_embedding_status(
    doc_id: int, status: str, session: Optional[AsyncSession] = None
) -> Optional[Document]:
    return await update_document(doc_id, embedding_status=status, session=session)


async def update_proposal_status(
    proposal_id: int, status: str, session: Optional[AsyncSession] = None
) -> Optional[Proposal]:
    return await update_proposal(proposal_id, status=status, session=session)


async def update_rfp_status(
    rfp_id: int, status: str, session: Optional[AsyncSession] = None
) -> Optional[RFP]:
    return await update_rfp(rfp_id, status=status, session=session)
